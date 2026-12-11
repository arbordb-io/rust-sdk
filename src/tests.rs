//! Codec vectors, validation errors, scripted-server round trips and security checks.

use std::future::Future;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

use crate::client::hit_cap;
use crate::error::sanitize_server_message;
use crate::learn::decode_learn_ack;
use crate::predict::{decode_predict_end, decode_predict_hit, KEY_STATUS_LEN};
use crate::recall::{decode_recall_end, decode_recall_hit};
use crate::search::{decode_search_end, decode_search_hit};
use crate::terms::{normalize_sparse, normalize_terms};
use crate::wire::*;
use crate::write::decode_upsert_ack;
use crate::*;

const SECRET: &str = "arb_supersecrettoken123";

fn le16(v: u16) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
fn le32(v: u32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
fn le64(v: u64) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
fn lef32(v: f32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}
fn ref_bytes(t: &str, id: &str) -> Vec<u8> {
    cat(&[
        &le16(t.len() as u16),
        t.as_bytes(),
        &le16(id.len() as u16),
        id.as_bytes(),
    ])
}
fn r(t: &str, id: &str) -> Ref {
    Ref::new(t, id.as_bytes())
}

fn invalid_msg<T: std::fmt::Debug>(res: Result<T>) -> String {
    match res {
        Err(Error::Invalid(m)) => m,
        other => panic!("want an Invalid error, got {other:?}"),
    }
}

// ---- terms ----

#[test]
fn term_id_is_fnv1a64() {
    assert_eq!(term_id(""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(term_id("a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(hash_isolation_key(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(hash_isolation_key(b""), 0xcbf2_9ce4_8422_2325);
}

#[test]
fn tokenize_matches_reference() {
    let pairs = tokenize("Apple apple, APPLE pie");
    assert_eq!(pairs.len(), 2);
    for p in &pairs {
        let want = if p.id == term_id("apple") { 3.0 } else { 1.0 };
        assert_eq!(p.weight, want);
    }
    assert!(pairs[0].id < pairs[1].id);

    let l1 = format!("{}aaaaaa", "x".repeat(64));
    let l2 = format!("{}bbbbbb", "x".repeat(64));
    let long = tokenize(&format!("{l1} {l2}"));
    assert_eq!(
        long,
        vec![TokenWeight {
            id: term_id(&"x".repeat(64)),
            weight: 2.0
        }]
    );

    assert!(tokenize("  ,.;  ").is_empty());
    assert_eq!(
        term_ids(&tokenize("a café")),
        normalize_terms(&[term_id("a"), term_id("caf")])
    );
    assert_eq!(
        query_terms("Ticket T-1042 closed"),
        normalize_terms(&[
            term_id("ticket"),
            term_id("t"),
            term_id("1042"),
            term_id("closed")
        ])
    );
}

#[test]
fn sparse_normalization_sorts_and_sums_duplicates() {
    let got = normalize_sparse(&[
        TokenWeight { id: 5, weight: 1.0 },
        TokenWeight { id: 2, weight: 2.0 },
        TokenWeight { id: 5, weight: 1.0 },
    ]);
    assert_eq!(
        got,
        vec![
            TokenWeight { id: 2, weight: 2.0 },
            TokenWeight { id: 5, weight: 2.0 }
        ]
    );
}

#[test]
fn episode_ids_are_nonzero_and_vary() {
    let a = new_episode_id().unwrap();
    let b = new_episode_id().unwrap();
    assert!(a != 0 && b != 0 && a != b);
}

// ---- frames ----

#[tokio::test]
async fn frame_header_layout() {
    let f = Frame {
        op: OP_SEARCH,
        flags: 0x02,
        stream_id: 0x0102_0304_0506_0708,
        episode: 0x1112_1314_1516_1718,
        payload: vec![0xAA],
    };
    let b = f.encode();
    let want = cat(&[
        b"RBRA",
        &le16(1),
        &[0x20, 0x02],
        &le64(0x0102_0304_0506_0708),
        &le64(0x1112_1314_1516_1718),
        &le32(1),
        &[0xAA],
    ]);
    assert_eq!(b, want);
    let back = read_frame(&mut &b[..]).await.unwrap();
    assert_eq!(back, f);
}

#[tokio::test]
async fn read_frame_rejects_oversized_payload_before_allocating() {
    let mut hdr = Frame {
        op: OP_RESULT,
        ..Frame::default()
    }
    .encode();
    hdr[24..28].copy_from_slice(&[0xff; 4]);
    // No payload follows: it must fail on the size alone.
    let err = read_frame(&mut &hdr[..]).await.unwrap_err();
    assert!(matches!(err, Error::FrameTooLarge { .. }), "{err:?}");
    let ok = Frame {
        op: OP_RESULT,
        payload: vec![0; 1024],
        ..Frame::default()
    }
    .encode();
    read_frame(&mut &ok[..]).await.unwrap();
}

#[tokio::test]
async fn read_frame_rejects_bad_magic_and_version() {
    let mut bad = Frame::default().encode();
    bad[0] = 0;
    assert!(matches!(
        read_frame(&mut &bad[..]).await,
        Err(Error::Protocol(_))
    ));
    let mut bad = Frame::default().encode();
    bad[4] = 9;
    assert!(matches!(
        read_frame(&mut &bad[..]).await,
        Err(Error::Protocol(_))
    ));
}

// ---- search ----

#[test]
fn search_encode() {
    let q = SearchRequest {
        terms: vec![9, 3, 9],
        limit: 7,
        embedding: vec![0.5, -1.0],
        isolation_key: 0xABCD,
        types: vec!["ticket".into()],
        ..SearchRequest::default()
    };
    // Auto with terms and a vector is hybrid, wire 2.
    let flags = 0x01 | (2 << 1) | 0x10 | 0x20;
    let want = cat(&[
        &le16(2),
        &le64(3),
        &le64(9),
        &le32(7),
        &[flags],
        &le64(0xABCD),
        &le32(2),
        &lef32(0.5),
        &lef32(-1.0),
        &[1],
        &le16(6),
        b"ticket",
    ]);
    assert_eq!(q.encode().unwrap(), want);

    let sparse = SearchRequest {
        terms: vec![1],
        ..SearchRequest::default()
    };
    assert_eq!(
        sparse.encode().unwrap(),
        cat(&[&le16(1), &le64(1), &le32(0), &[0x00]])
    );
    let dense = SearchRequest {
        embedding: vec![1.0],
        ..SearchRequest::default()
    };
    assert_eq!(
        dense.encode().unwrap(),
        cat(&[&le16(0), &le32(0), &[1 << 1 | 0x10], &le32(1), &lef32(1.0)])
    );
    for (mode, wire) in [
        (SearchMode::Sparse, 0u8),
        (SearchMode::Dense, 1),
        (SearchMode::Hybrid, 2),
    ] {
        let b = SearchRequest {
            mode,
            terms: vec![1],
            embedding: vec![1.0],
            ..SearchRequest::default()
        }
        .encode()
        .unwrap();
        let flags = b[2 + 8 + 4];
        assert_eq!((flags >> 1) & 0x07, wire, "{mode:?}");
        assert_eq!(flags & 0xC0, 0);
    }
}

#[test]
fn search_validation() {
    assert!(SearchRequest::default().encode().is_err());
    let many: Vec<u64> = (0..=MAX_QUERY_TERMS as u64).collect();
    let m = invalid_msg(
        SearchRequest {
            terms: many,
            ..SearchRequest::default()
        }
        .encode(),
    );
    assert!(m.contains("at most 256"), "{m}");
    let nine: Vec<String> = (0..9).map(|i| format!("t{i}")).collect();
    let m = invalid_msg(
        SearchRequest {
            terms: vec![1],
            types: nine,
            ..SearchRequest::default()
        }
        .encode(),
    );
    assert!(m.contains("at most 8 types"), "{m}");
    let m = invalid_msg(
        SearchRequest {
            embedding: vec![0.0; 65536],
            ..SearchRequest::default()
        }
        .encode(),
    );
    assert!(m.contains("65535"), "{m}");
}

#[test]
fn search_decoders() {
    let hit = search_hit(0x1_0000_0002, 0.75, 0x08, "ticket", "T-1");
    let h = decode_search_hit(&hit).unwrap();
    assert_eq!(
        h,
        SearchHit {
            ref_type: "ticket".into(),
            ref_id: b"T-1".to_vec(),
            score: 0.75,
            fired: true
        }
    );
    assert!(decode_search_hit(&hit[..13]).is_err());
    assert!(decode_search_hit(&cat(&[&le64(1), &lef32(0.5), &ref_bytes("doc", "a")])).is_err());
    assert_eq!(decode_search_end(&search_end(77, 2, 1)).unwrap(), (77, 1));
    assert!(decode_search_end(&[0; 9]).is_err());
    assert!(decode_search_end(&[0; 11]).is_err());
}

fn search_hit(reserved: u64, score: f32, flags: u8, t: &str, id: &str) -> Vec<u8> {
    cat(&[&le64(reserved), &lef32(score), &[flags], &ref_bytes(t, id)])
}
fn search_end(ep: u64, returned: u8, generated: u8) -> Vec<u8> {
    cat(&[&le64(ep), &[returned, generated]])
}

// ---- recall ----

fn feature_cue(terms: &[u64], emb: &[f32]) -> Vec<u8> {
    let mut b = cat(&[&[1], &le16(terms.len() as u16)]);
    for t in terms {
        b.extend(le64(*t));
    }
    b.extend(le32(emb.len() as u32));
    for e in emb {
        b.extend(lef32(*e));
    }
    b
}

#[test]
fn recall_encode() {
    let req = RecallRequest {
        cues: vec![
            Cue::Features {
                terms: vec![9, 3, 9],
                embedding: vec![0.5],
            },
            Cue::Reference(r("product", "a")),
        ],
        limit: 7,
        isolation_key: 0xABCD,
        types: vec!["product".into()],
        episode: 11,
        new_episode: false,
    };
    let want = cat(&[
        &[2],
        &feature_cue(&[3, 9], &[0.5]),
        &[2],
        &ref_bytes("product", "a"),
        &le32(7),
        &[0x01 | 0x02],
        &le64(0xABCD),
        &[1],
        &le16(7),
        b"product",
    ]);
    assert_eq!(req.encode().unwrap(), want);

    let one = |cue: Cue| {
        RecallRequest {
            cues: vec![cue],
            ..RecallRequest::default()
        }
        .encode()
        .unwrap()
    };
    let tail = cat(&[&le32(0), &[0]]);
    assert_eq!(
        one(Cue::terms(vec![1])),
        cat(&[&[1], &feature_cue(&[1], &[]), &tail])
    );
    assert_eq!(
        one(Cue::Features {
            terms: vec![],
            embedding: vec![1.0]
        }),
        cat(&[&[1], &feature_cue(&[], &[1.0]), &tail])
    );
    assert_eq!(
        one(Cue::Reference(r("uuid", "0123456789abcdef"))),
        cat(&[&[1], &[2], &ref_bytes("uuid", "0123456789abcdef"), &tail])
    );
    assert_eq!(
        one(Cue::Carried(r("event", "a"))),
        cat(&[&[1], &[3], &ref_bytes("event", "a"), &tail])
    );

    let new = RecallRequest {
        cues: vec![Cue::terms(vec![1])],
        new_episode: true,
        ..RecallRequest::default()
    };
    assert_eq!(
        new.encode().unwrap(),
        cat(&[&[1], &feature_cue(&[1], &[]), &le32(0), &[0x04]])
    );

    let eight = RecallRequest {
        cues: (1..=MAX_CUES as u64).map(|i| Cue::terms(vec![i])).collect(),
        ..RecallRequest::default()
    };
    assert_eq!(eight.encode().unwrap()[0], MAX_CUES as u8);

    let carry = |n: usize| {
        let mut cues = vec![Cue::terms(vec![1])];
        cues.extend((0..n).map(|i| Cue::Carried(Ref::new("event", vec![b'a' + i as u8]))));
        RecallRequest {
            cues,
            ..RecallRequest::default()
        }
    };
    let want = cat(&[
        &[4],
        &feature_cue(&[1], &[]),
        &[3],
        &ref_bytes("event", "a"),
        &[3],
        &ref_bytes("event", "b"),
        &[3],
        &ref_bytes("event", "c"),
        &tail,
    ]);
    assert_eq!(carry(MAX_CARRIED).encode().unwrap(), want);
}

#[test]
fn recall_validation() {
    let ok = Cue::terms(vec![1]);
    let case = |req: RecallRequest, msg: &str| {
        let m = invalid_msg(req.encode());
        assert!(m.contains(msg), "want {msg:?} in {m:?}");
    };
    case(RecallRequest::default(), "1..8 cues");
    case(
        RecallRequest {
            cues: vec![ok.clone(); 9],
            ..RecallRequest::default()
        },
        "1..8 cues",
    );
    case(
        RecallRequest {
            cues: vec![ok.clone(), Cue::terms(vec![])],
            ..RecallRequest::default()
        },
        "cue 1",
    );
    case(
        RecallRequest {
            cues: vec![Cue::Reference(Ref::new("doc", vec![]))],
            ..RecallRequest::default()
        },
        "non-empty type and id",
    );
    case(
        RecallRequest {
            cues: vec![Cue::Reference(Ref::new("", b"a".to_vec()))],
            ..RecallRequest::default()
        },
        "non-empty type and id",
    );
    case(
        RecallRequest {
            cues: vec![Cue::terms((0..=256).collect())],
            ..RecallRequest::default()
        },
        "at most 256",
    );
    case(
        RecallRequest {
            cues: vec![ok.clone()],
            types: (0..9).map(|i| i.to_string()).collect(),
            ..RecallRequest::default()
        },
        "at most 8 types",
    );
    case(
        RecallRequest {
            cues: vec![ok.clone()],
            episode: 3,
            new_episode: true,
            ..RecallRequest::default()
        },
        "new_episode",
    );
    let mut cues = vec![ok];
    cues.extend((0..4).map(|i| Cue::Carried(Ref::new("event", vec![b'a' + i]))));
    case(
        RecallRequest {
            cues,
            ..RecallRequest::default()
        },
        "at most 3 carried cues",
    );
    case(
        RecallRequest {
            cues: vec![Cue::Reference(Ref::new("doc", vec![0; 65536]))],
            ..RecallRequest::default()
        },
        "u16 length",
    );
}

fn recall_hit(head: u64, flags: u8, cues: u8, t: &str, id: &str) -> Vec<u8> {
    cat(&[&le64(head), &[flags, cues], &ref_bytes(t, id), &[0; 10]])
}

#[test]
fn recall_hit_decodes_bytes() {
    let raw: Vec<u8> = vec![
        0x11, 0x22, 0x33, 0x44, 0x01, 0, 0, 0, 0x0b, 0x03, 0x03, 0, b'd', b'o', b'c', 0x02, 0,
        b'p', b'k', 0x02, 0, 0, 0, 0, 0, 0, 0, 0xf8, 0x3f,
    ];
    // 8 reserved, flags, cues, type, id, 10 reserved.
    let raw = [&raw[..19], &[0; 10][..]].concat();
    let h = decode_recall_hit(&raw).unwrap();
    assert_eq!(
        h,
        RecallHit {
            ref_type: "doc".into(),
            ref_id: b"pk".to_vec(),
            learned: true,
            generated: false,
            fired: true,
            cues: 3
        }
    );
    assert!(decode_recall_hit(&raw[..raw.len() - 10]).is_err());
    assert!(decode_recall_hit(&raw[..raw.len() - 1]).is_err());
    assert!(decode_recall_hit(&raw[8..]).is_err());
    let mut trailing = raw.clone();
    trailing.push(0);
    assert!(decode_recall_hit(&trailing).is_err());
}

#[test]
fn recall_hit_learned_flag() {
    for (flags, learned) in [
        (0x00, false),
        (0x01, true),
        (0x02, true),
        (0x03, true),
        (0x10, true),
        (0x04, false),
        (0x08, false),
        (0x0c, false),
        (0x18, true),
    ] {
        let h = decode_recall_hit(&recall_hit(0, flags, 0, "doc", "a")).unwrap();
        assert_eq!(h.learned, learned, "flags {flags:#04x}");
    }
}

fn recall_end(ep: u64, outcome: u8, capped: u8, carried: u8, generated: u8, gcues: u8) -> Vec<u8> {
    cat(&[
        &le64(ep),
        &[outcome],
        &[0xAA; 11],
        &[capped, carried, generated, gcues],
        &[0xAA; 2],
    ])
}

#[test]
fn recall_end_decodes_bytes() {
    let (ep, l) = decode_recall_end(&recall_end(0x0807_0605_0403_0201, 4, 1, 14, 15, 16)).unwrap();
    assert_eq!(ep, 0x0807_0605_0403_0201);
    assert_eq!(
        l,
        RecallLearning {
            outcome: LearningOutcome::Failed,
            carried: 14,
            generated: 15,
            generated_cues: 16,
            capped: true
        }
    );
    for (n, want) in [
        (1, LearningOutcome::Applied),
        (2, LearningOutcome::NothingYet),
        (3, LearningOutcome::Absent),
    ] {
        assert_eq!(
            decode_recall_end(&recall_end(0, n, 0, 0, 0, 0))
                .unwrap()
                .1
                .outcome,
            want
        );
    }
    assert!(decode_recall_end(&recall_end(0, 0, 0, 0, 0, 0)).is_err());
    assert!(decode_recall_end(&recall_end(0, 5, 0, 0, 0, 0)).is_err());
    assert!(decode_recall_end(&[0; 25]).is_err());
    assert!(decode_recall_end(&[0; 27]).is_err());
}

// ---- learn ----

#[test]
fn learn_encode() {
    let drew = vec![r("product", "a"), r("uuid", "0123456789abcdef")];
    let req = LearnRequest {
        episode: 9,
        acted: true,
        reward: Some(1.0),
        drew_on: drew.clone(),
        close: true,
        ..LearnRequest::default()
    };
    let want = cat(&[
        &[0x01 | 0x02 | 0x04 | 0x08],
        &lef32(1.0),
        &[2],
        &ref_bytes("product", "a"),
        &ref_bytes("uuid", "0123456789abcdef"),
    ]);
    assert_eq!(req.encode().unwrap(), want);

    let base = LearnRequest {
        episode: 9,
        ..LearnRequest::default()
    };
    let with = |f: &dyn Fn(&mut LearnRequest)| {
        let mut q = base.clone();
        f(&mut q);
        q.encode().unwrap()
    };
    assert_eq!(
        with(&|q| q.reward = Some(-1.0)),
        cat(&[&[0x02], &lef32(-1.0)])
    );
    assert_eq!(
        with(&|q| q.reward = Some(0.0)),
        cat(&[&[0x02], &lef32(0.0)])
    );
    assert_eq!(with(&|q| q.acted = true), [0x01]);
    assert_eq!(with(&|q| q.close = true), [0x04]);
    assert_eq!(
        with(&|q| {
            q.acted = true;
            q.close = true
        }),
        [0x05]
    );
    assert_eq!(
        with(&|q| q.drew_on = drew[..1].to_vec()),
        cat(&[&[0x08, 1], &ref_bytes("product", "a")])
    );

    assert!(matches!(
        LearnRequest {
            acted: true,
            ..LearnRequest::default()
        }
        .encode(),
        Err(Error::NoEpisode)
    ));
    assert!(base.encode().is_err());

    let sixteen: Vec<Ref> = (0..MAX_DREW_ON as u8)
        .map(|i| Ref::new("event", vec![b'a' + i]))
        .collect();
    let b = with(&|q| q.drew_on = sixteen.clone());
    assert_eq!(b[1], MAX_DREW_ON as u8);
}

#[test]
fn learn_validation() {
    let msg = |f: &dyn Fn(&mut LearnRequest)| {
        let mut q = LearnRequest {
            episode: 9,
            ..LearnRequest::default()
        };
        f(&mut q);
        invalid_msg(q.encode())
    };
    assert!(msg(&|q| q.reward = Some(f32::NAN)).contains("[-1, 1]"));
    assert!(msg(&|q| q.reward = Some(1.5)).contains("[-1, 1]"));
    assert!(msg(&|q| q.reward = Some(-3.0)).contains("[-1, 1]"));
    assert!(
        msg(&|q| q.drew_on = (0..17).map(|i| Ref::new("t", vec![i + 1])).collect())
            .contains("1..16 references")
    );
    assert!(
        msg(&|q| q.drew_on = vec![Ref::new("", b"a".to_vec())]).contains("non-empty type and id")
    );
    assert!(msg(&|q| q.drew_on = vec![Ref::new("doc", vec![])]).contains("non-empty type and id"));
    assert!(msg(&|q| q.drew_on = vec![Ref::new("doc", vec![0; 65536])]).contains("u16 length"));
}

#[test]
fn learn_scoped_reward() {
    let drew = vec![r("product", "a")];
    let q = LearnRequest {
        episode: 9,
        reward: Some(-1.0),
        drew_on: drew.clone(),
        scoped_reward: true,
        ..LearnRequest::default()
    };
    assert_eq!(
        q.encode().unwrap(),
        cat(&[
            &[0x02 | 0x08 | 0x20],
            &lef32(-1.0),
            &[1],
            &ref_bytes("product", "a")
        ])
    );
    let q2 = LearnRequest {
        acted: true,
        close: true,
        reward: Some(0.5),
        ..q.clone()
    };
    assert_eq!(q2.encode().unwrap()[0], 0x01 | 0x02 | 0x04 | 0x08 | 0x20);
    let unscoped = LearnRequest {
        scoped_reward: false,
        ..q.clone()
    };
    assert_eq!(unscoped.encode().unwrap()[0], 0x0a);
    let m = invalid_msg(
        LearnRequest {
            reward: None,
            ..q.clone()
        }
        .encode(),
    );
    assert!(m.contains("requires reward"), "{m}");
    let m = invalid_msg(
        LearnRequest {
            drew_on: vec![],
            ..q.clone()
        }
        .encode(),
    );
    assert!(m.contains("non-empty drew_on"), "{m}");
    let m = invalid_msg(
        LearnRequest {
            episode: 9,
            acted: true,
            scoped_reward: true,
            ..LearnRequest::default()
        }
        .encode(),
    );
    assert!(m.contains("requires reward"), "{m}");
}

#[test]
fn learn_ack_length() {
    for n in [0usize, 3, 5] {
        let e = decode_learn_ack(&vec![0; n]).unwrap_err().to_string();
        assert!(e.contains("want 4"), "{e}");
    }
    assert_eq!(
        decode_learn_ack(&[1, 2, 3, 4]).unwrap(),
        LearnReport {
            drew_on: 1,
            drew_on_generated: 2,
            trace: 3,
            trace_generated: 4
        }
    );
}

// ---- upsert and delete ----

#[test]
fn upsert_encode() {
    let req = UpsertRequest {
        ref_type: "ticket".into(),
        ref_id: b"T-1".to_vec(),
        dense: vec![1.0],
        sparse: vec![
            TokenWeight { id: 5, weight: 1.0 },
            TokenWeight { id: 2, weight: 2.0 },
            TokenWeight { id: 5, weight: 1.0 },
        ],
        isolation_key: 77,
        generated: true,
        episode: 4,
    };
    // Text length 0, no metadata block, provenance carries only the generated bit.
    let want = cat(&[
        &le16(6),
        b"ticket",
        &le16(3),
        b"T-1",
        &[0x01 | 0x02 | 0x04 | 0x20],
        &le32(0),
        &le32(1),
        &lef32(1.0),
        &le16(2),
        &le64(2),
        &le64(5),
        &lef32(2.0),
        &lef32(2.0),
        &le64(77),
        &[0x20],
    ]);
    assert_eq!(req.encode().unwrap(), want);

    let plain = UpsertRequest {
        ref_id: b"0123456789abcdef".to_vec(),
        ..UpsertRequest::default()
    };
    assert_eq!(
        plain.encode().unwrap(),
        cat(&[
            &le16(4),
            b"uuid",
            &le16(16),
            b"0123456789abcdef",
            &[0],
            &le32(0)
        ])
    );
    let empty_type = UpsertRequest {
        ref_type: String::new(),
        ..plain.clone()
    };
    assert_eq!(empty_type.encode().unwrap(), plain.encode().unwrap());

    assert!(UpsertRequest::default().encode().is_err());
    let m = invalid_msg(
        UpsertRequest {
            dense: vec![0.0; 65536],
            ..plain.clone()
        }
        .encode(),
    );
    assert!(m.contains("65535"), "{m}");
    let m = invalid_msg(
        UpsertRequest {
            sparse: (0..65536u64)
                .map(|id| TokenWeight { id, weight: 1.0 })
                .collect(),
            ..plain
        }
        .encode(),
    );
    assert!(m.contains("65535"), "{m}");
}

#[test]
fn delete_encode() {
    let head = cat(&[&le16(3), b"doc", &le16(1), b"x"]);
    let d = DeleteRequest {
        ref_type: "doc".into(),
        ref_id: b"x".to_vec(),
        isolation_key: 0,
    };
    assert_eq!(d.encode().unwrap(), head);
    let d9 = DeleteRequest {
        isolation_key: 9,
        ..d
    };
    assert_eq!(d9.encode().unwrap(), cat(&[&head, &[1], &le64(9)]));
    assert!(DeleteRequest::default().encode().is_err());
}

#[test]
fn upsert_ack_length() {
    for n in [0usize, 8, 10] {
        let e = decode_upsert_ack(&vec![0; n]).unwrap_err().to_string();
        assert!(e.contains("want 9"), "{e}");
    }
    assert!(
        decode_upsert_ack(&cat(&[&le64(0x2_0000_0005), &[0x08]]))
            .unwrap()
            .fired
    );
    assert!(!decode_upsert_ack(&cat(&[&le64(5), &[0]])).unwrap().fired);
}

// ---- predict ----

fn predict_hit(rank: u16, kind: u8, share: f64, t: &str, id: &str) -> Vec<u8> {
    cat(&[
        &le16(rank),
        &[kind],
        &le64(share.to_bits()),
        &le64(0xA5A5_A5A5_A5A5_A5A5),
        &ref_bytes(t, id),
    ])
}

/// A predict end frame; every byte the SDK skips is filled with 0xAA to prove it is ignored.
fn predict_end(status: u8, flags: u8, generation: u64, unresolved: u16, returned: u16) -> Vec<u8> {
    cat(&[
        &[3, 3, status, flags],
        &le64(generation),
        &[0xAA; 26],
        &le16(unresolved),
        &le16(returned),
        &[0xAA; 4],
        &[0xAA; 32],
    ])
}

#[test]
fn predict_encode() {
    let req = PredictShareRequest {
        cues: vec![r("state", "a"), r("state", "bc")],
        isolation_key: 0x61,
        types: vec!["next".into()],
        min_generation: 5,
        work_budget: 64,
    };
    let want = cat(&[
        &[3, 2],
        &ref_bytes("state", "a"),
        &ref_bytes("state", "bc"),
        &[0x01 | 0x02 | 0x04],
        &le64(0x61),
        &[1],
        &le16(4),
        b"next",
        &le64(5),
        &le32(64),
    ]);
    assert_eq!(req.encode().unwrap(), want);
    let plain = PredictShareRequest {
        cues: vec![r("s", "x")],
        ..PredictShareRequest::default()
    };
    assert_eq!(
        plain.encode().unwrap(),
        cat(&[&[3, 1], &ref_bytes("s", "x"), &[0], &le32(0)])
    );
    assert!(PredictShareRequest::default().encode().is_err());
    assert!(PredictShareRequest {
        cues: vec![r("s", "x"); 9],
        ..PredictShareRequest::default()
    }
    .encode()
    .is_err());
    assert!(PredictShareRequest {
        work_budget: MAX_PREDICT_WORK + 1,
        ..plain
    }
    .encode()
    .is_err());
}

#[test]
fn predict_decoders_refuse_malformed_frames() {
    let good = predict_hit(1, 4, 0.5, "next", "x");
    assert_eq!(decode_predict_hit(&good).unwrap().share, 0.5);
    assert!(decode_predict_hit(&good[..good.len() - 1]).is_err());
    let mut trailing = good.clone();
    trailing.push(0);
    assert!(decode_predict_hit(&trailing).is_err());
    assert!(decode_predict_hit(&predict_hit(1, 1, 0.5, "next", "x")).is_err());

    let end = |status, returned| predict_end(status, 0x01, 2, 0, returned);
    let res = decode_predict_end(&end(6, 0), vec![]).unwrap();
    assert_eq!(res.status, PredictStatus::Incomplete);
    assert!(res.capped);
    let hit = decode_predict_hit(&good).unwrap();
    assert!(decode_predict_end(&end(6, 1), vec![hit.clone()]).is_err());
    assert!(decode_predict_end(&end(5, 1), vec![hit]).is_err());
    assert!(decode_predict_end(&end(1, 0), vec![]).is_err());
    assert!(decode_predict_end(&end(7, 0), vec![]).is_err());
    assert!(decode_predict_end(&end(2, 0)[..46], vec![]).is_err());
    assert!(decode_predict_end(&end(2, 1), vec![]).is_err());
    let mut v2 = end(2, 0);
    v2[0] = 2;
    assert!(matches!(
        decode_predict_end(&v2, vec![]),
        Err(Error::PredictUnsupported(_))
    ));
    let mut wrong = end(2, 0);
    wrong[1] = 4;
    assert!(decode_predict_end(&wrong, vec![]).is_err());
    let mut flags = end(2, 0);
    flags[3] = 0x08;
    assert!(decode_predict_end(&flags, vec![]).is_err());
}

// ---- scripted server ----

/// Frames written back, encoded; `None` closes the connection.
type Script = Arc<dyn Fn(usize, &Frame) -> Option<Vec<Vec<u8>>> + Send + Sync>;

struct Server {
    addr: SocketAddr,
    requests: mpsc::UnboundedReceiver<Frame>,
    auths: mpsc::UnboundedReceiver<Vec<u8>>,
    conns: Arc<AtomicUsize>,
}

fn fr(op: u8, payload: Vec<u8>) -> Vec<u8> {
    Frame {
        op,
        payload,
        ..Frame::default()
    }
    .encode()
}

async fn serve_conn<S: AsyncRead + AsyncWrite + Unpin>(
    mut s: S,
    n: usize,
    script: Script,
    req_tx: mpsc::UnboundedSender<Frame>,
    auth_tx: mpsc::UnboundedSender<Vec<u8>>,
) {
    while let Ok(f) = read_frame(&mut s).await {
        let replies = match f.op {
            OP_HELLO => Some(vec![]),
            OP_AUTH => {
                let _ = auth_tx.send(f.payload.clone());
                Some(vec![fr(OP_CAPAB, vec![])])
            }
            OP_CAPAB => Some(vec![fr(OP_READY, vec![])]),
            _ => {
                let _ = req_tx.send(f.clone());
                script(n, &f)
            }
        };
        let Some(replies) = replies else { return };
        for r in replies {
            if s.write_all(&r).await.is_err() {
                return;
            }
        }
    }
}

async fn start_server(
    tls: Option<tokio_rustls::TlsAcceptor>,
    script: impl Fn(usize, &Frame) -> Option<Vec<Vec<u8>>> + Send + Sync + 'static,
) -> Server {
    let ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = ln.local_addr().unwrap();
    let script: Script = Arc::new(script);
    let (req_tx, requests) = mpsc::unbounded_channel();
    let (auth_tx, auths) = mpsc::unbounded_channel();
    let conns = Arc::new(AtomicUsize::new(0));
    let counter = conns.clone();
    tokio::spawn(async move {
        loop {
            let Ok((tcp, _)) = ln.accept().await else {
                return;
            };
            let n = counter.fetch_add(1, Ordering::SeqCst) + 1;
            let (script, req_tx, auth_tx, tls) =
                (script.clone(), req_tx.clone(), auth_tx.clone(), tls.clone());
            tokio::spawn(async move {
                match tls {
                    None => serve_conn(tcp, n, script, req_tx, auth_tx).await,
                    Some(acceptor) => {
                        if let Ok(s) = acceptor.accept(tcp).await {
                            serve_conn(s, n, script, req_tx, auth_tx).await
                        }
                    }
                }
            });
        }
    });
    Server {
        addr,
        requests,
        auths,
        conns,
    }
}

fn plain_cfg(addr: SocketAddr) -> Config {
    Config {
        plaintext: true,
        ..Config::new(addr.to_string(), "tok", "default")
    }
}

async fn connect(srv: &Server) -> Client {
    Client::connect(plain_cfg(srv.addr)).await.unwrap()
}

#[tokio::test]
async fn search_round_trip() {
    let mut srv = start_server(None, |_, req| {
        Some(vec![
            fr(
                OP_RESULT,
                search_hit(0x1_0000_0002, 0.75, 0x08, "ticket", "T-1"),
            ),
            fr(OP_RESULT, search_hit(3, 0.5, 0, "uuid", "0123456789abcdef")),
            fr(OP_RESULT_END, search_end(req.episode, 2, 1)),
        ])
    })
    .await;
    let c = connect(&srv).await;
    let req = SearchRequest {
        terms: query_terms("refund"),
        limit: 5,
        episode: 42,
        ..SearchRequest::default()
    };
    let res = c.search(&req).await.unwrap();
    let f = srv.requests.recv().await.unwrap();
    assert_eq!((f.op, f.episode), (OP_SEARCH, 42));
    assert_eq!(f.payload, req.encode().unwrap());
    assert_eq!(res.episode_id, 42);
    assert_eq!(res.generated, 1);
    assert_eq!(res.hits.len(), 2);
    assert!(res.hits[0].fired && !res.hits[1].fired);
    assert_eq!(res.hits[1].ref_id, b"0123456789abcdef");
}

#[tokio::test]
async fn server_error_keeps_connection() {
    let srv = start_server(None, |_, req| {
        Some(vec![if req.op == OP_FLUSH {
            fr(OP_ERROR, b"boom".to_vec())
        } else {
            fr(OP_PONG, vec![])
        }])
    })
    .await;
    let c = connect(&srv).await;
    match c.flush().await {
        Err(Error::Server(se)) => assert_eq!((se.op, se.message.as_str()), (OP_FLUSH, "boom")),
        other => panic!("{other:?}"),
    }
    c.ping().await.unwrap();
    assert_eq!(srv.conns.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn recall_round_trip_and_new_episode() {
    let mut srv = start_server(None, |_, _| {
        Some(vec![
            fr(OP_RESULT, recall_hit(0, 0x01, 0, "faq", "faq-42")),
            fr(OP_RESULT, recall_hit(0, 0x0c, 3, "ticket", "T-9")),
            fr(OP_RESULT_END, recall_end(0xBEEF, 1, 0, 0, 1, 0)),
        ])
    })
    .await;
    let c = connect(&srv).await;
    let req = RecallRequest {
        cues: vec![
            Cue::terms(query_terms("refund")),
            Cue::Reference(r("ticket", "T-1")),
        ],
        new_episode: true,
        ..RecallRequest::default()
    };
    let res = c.recall(&req).await.unwrap();
    let f = srv.requests.recv().await.unwrap();
    assert_eq!((f.op, f.episode), (OP_RECALL, EPISODE_NONE));
    assert_eq!(f.payload, req.encode().unwrap());
    assert_eq!(res.episode_id, 0xBEEF);
    assert_eq!(res.learning.outcome, LearningOutcome::Applied);
    assert_eq!(res.learning.generated, 1);
    assert!(res.hits[0].learned && !res.hits[0].fired);
    assert!(!res.hits[1].learned && res.hits[1].generated && res.hits[1].fired);
    assert_eq!(res.hits[1].cues, 3);
}

#[tokio::test]
async fn recall_malformed_hit_is_refused() {
    let srv = start_server(None, |_, _| {
        Some(vec![
            fr(OP_RESULT, vec![1, 2, 3]),
            fr(OP_RESULT_END, recall_end(0, 1, 0, 0, 0, 0)),
        ])
    })
    .await;
    let c = connect(&srv).await;
    let req = RecallRequest {
        cues: vec![Cue::terms(vec![1])],
        ..RecallRequest::default()
    };
    assert!(matches!(c.recall(&req).await, Err(Error::Protocol(_))));
}

#[tokio::test]
async fn upsert_and_learn_round_trip() {
    let mut srv = start_server(None, |_, req| {
        Some(vec![match req.op {
            OP_UPSERT => fr(
                OP_ACK,
                cat(&[&le64(5), &[if req.episode != 0 { 0x08 } else { 0 }]]),
            ),
            OP_LEARN => fr(OP_ACK, vec![1, 0, 3, 1]),
            _ => fr(OP_ERROR, b"unknown episode".to_vec()),
        }])
    })
    .await;
    let c = connect(&srv).await;
    let up = UpsertRequest {
        ref_type: "event".into(),
        ref_id: b"e-1".to_vec(),
        sparse: tokenize("checkout failed"),
        episode: 11,
        ..UpsertRequest::default()
    };
    assert!(c.upsert_atom(&up).await.unwrap().fired);
    let f = srv.requests.recv().await.unwrap();
    assert_eq!((f.op, f.episode), (OP_UPSERT, 11));
    assert_eq!(f.payload, up.encode().unwrap());
    let up0 = UpsertRequest { episode: 0, ..up };
    assert!(!c.upsert_atom(&up0).await.unwrap().fired);

    let l = LearnRequest {
        episode: 11,
        reward: Some(1.0),
        drew_on: vec![r("event", "e-1")],
        close: true,
        ..LearnRequest::default()
    };
    let rep = c.learn(&l).await.unwrap();
    assert_eq!(
        rep,
        LearnReport {
            drew_on: 1,
            drew_on_generated: 0,
            trace: 3,
            trace_generated: 1
        }
    );
    let _ = srv.requests.recv().await;
    let f = srv.requests.recv().await.unwrap();
    assert_eq!((f.op, f.episode), (OP_LEARN, 11));

    let delete = DeleteRequest {
        ref_type: "event".into(),
        ref_id: b"e-1".to_vec(),
        isolation_key: 0,
    };
    match c.delete(&delete).await {
        Err(Error::Server(se)) => assert_eq!(se.message, "unknown episode"),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn predict_round_trip() {
    let mut srv = start_server(None, |_, _| {
        Some(vec![
            fr(OP_RESULT, predict_hit(1, 4, 0.75, "faq", "faq-42")),
            fr(OP_RESULT, predict_hit(2, 4, 0.125, "faq", "faq-7")),
            fr(OP_RESULT_END, predict_end(2, 0x04, 9, 1, 2)),
        ])
    })
    .await;
    let c = connect(&srv).await;
    let req = PredictShareRequest {
        cues: vec![r("product", "p-1")],
        isolation_key: 7,
        types: vec!["faq".into()],
        ..PredictShareRequest::default()
    };
    let res = c.predict_share(&req).await.unwrap();
    let f = srv.requests.recv().await.unwrap();
    assert_eq!((f.op, f.episode), (OP_PREDICT, EPISODE_NONE));
    assert_eq!(f.payload, req.encode().unwrap());
    assert_eq!(res.status, PredictStatus::Answered);
    assert_eq!(res.status.to_string(), "answered");
    assert_eq!((res.generation, res.unresolved), (9, 1));
    assert!(!res.capped && res.truncated);
    assert_eq!(res.hits.len(), 2);
    assert_eq!(res.hits[0].ref_id, b"faq-42");
    assert_eq!(res.hits[0].share, 0.75);
    assert_eq!(res.hits[1].rank, 2);
}

#[tokio::test]
async fn predict_on_an_older_server_is_unsupported() {
    for msg in ["unknown op", "predict version unsupported"] {
        let srv = start_server(None, move |_, _| {
            Some(vec![fr(OP_ERROR, msg.as_bytes().to_vec())])
        })
        .await;
        let c = connect(&srv).await;
        let req = PredictShareRequest {
            cues: vec![r("s", "x")],
            ..PredictShareRequest::default()
        };
        assert!(
            matches!(
                c.predict_share(&req).await,
                Err(Error::PredictUnsupported(_))
            ),
            "{msg}"
        );
    }
}

#[tokio::test]
async fn observe_status_round_trip() {
    let payload = cat(&[
        &[0, 0x16],
        &le64(5),
        &le64(12),
        &[1],
        &[0xAA; 64],
    ]);
    assert_eq!(payload.len(), KEY_STATUS_LEN);
    let p2 = payload.clone();
    let mut srv = start_server(None, move |n, req| {
        assert_eq!(req.op, OP_OBSERVE);
        let mut p = p2.clone();
        if n > 1 {
            p.pop();
        }
        Some(vec![fr(OP_RESULT, p)])
    })
    .await;
    let c = connect(&srv).await;
    let s = c.observe_status(5).await.unwrap();
    assert_eq!(
        s,
        KeyStatus {
            present: true,
            generation: 12
        }
    );
    let f = srv.requests.recv().await.unwrap();
    assert_eq!(f.payload, cat(&[&[0x16], &le64(5)]));
}

#[tokio::test]
async fn observe_status_short_reply_is_refused() {
    let srv = start_server(None, |_, _| Some(vec![fr(OP_RESULT, vec![0; 82])])).await;
    let c = connect(&srv).await;
    let e = c.observe_status(5).await.unwrap_err().to_string();
    assert!(e.contains("want 83"), "{e}");
}

#[tokio::test]
async fn auth_pins_the_namespace_and_requests_carry_none() {
    let mut srv = start_server(None, |_, _| {
        Some(vec![fr(OP_RESULT_END, search_end(0, 0, 0))])
    })
    .await;
    let c = Client::connect(Config {
        plaintext: true,
        ..Config::new(srv.addr.to_string(), "tok", "second")
    })
    .await
    .unwrap();
    let auth = srv.auths.recv().await.unwrap();
    assert_eq!(auth, cat(&[&le16(3), b"tok", &le16(6), b"second"]));
    let req = SearchRequest {
        terms: query_terms("hello"),
        ..SearchRequest::default()
    };
    c.search(&req).await.unwrap();
    let f = srv.requests.recv().await.unwrap();
    assert_eq!(f.payload, req.encode().unwrap());
    assert!(!f.payload.windows(6).any(|w| w == b"second"));
}

#[tokio::test]
async fn closed_client_refuses_requests() {
    let srv = start_server(None, |_, _| Some(vec![fr(OP_PONG, vec![])])).await;
    let c = connect(&srv).await;
    c.close();
    assert!(matches!(c.ping().await, Err(Error::Closed)));
}

// ---- security ----

#[tokio::test]
async fn config_rejects_contradictory_tls_settings() {
    let base = Config::new("127.0.0.1:1", "", "");
    for cfg in [
        Config {
            plaintext: true,
            insecure_skip_verify: true,
            ..base.clone()
        },
        Config {
            plaintext: true,
            root_certs: vec![vec![1]],
            ..base.clone()
        },
    ] {
        match Client::connect(cfg).await {
            Err(Error::Config(m)) => assert!(m.contains("contradictory"), "{m}"),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn tls_server_name_comes_from_the_address() {
    for (addr, host) in [
        ("db.example.com:7000", "db.example.com"),
        ("[::1]:7474", "::1"),
        ("127.0.0.1:1", "127.0.0.1"),
        ("name", "name"),
    ] {
        assert_eq!(Config::new(addr, "", "").host(), host);
    }
    assert!(Config::new("db.example.com:7000", "", "")
        .server_name()
        .is_ok());
    assert!(Config::new("127.0.0.1:1", "", "").tls_config().is_ok());
    let bad = Config {
        root_certs: vec![vec![1, 2, 3]],
        ..Config::new("h:1", "", "")
    };
    assert!(matches!(bad.tls_config(), Err(Error::Config(_))));
}

fn self_signed() -> (Vec<u8>, tokio_rustls::TlsAcceptor) {
    let ck = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    let cert = ck.cert.der().to_vec();
    let key = rustls::pki_types::PrivatePkcs8KeyDer::from(ck.key_pair.serialize_der());
    let cfg = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_no_client_auth()
    .with_single_cert(vec![cert.clone().into()], key.into())
    .unwrap();
    (cert, tokio_rustls::TlsAcceptor::from(Arc::new(cfg)))
}

#[tokio::test]
async fn tls_default_and_options() {
    let (cert, acceptor) = self_signed();
    let srv = start_server(Some(acceptor), |_, _| Some(vec![fr(OP_PONG, vec![])])).await;
    let addr = format!("localhost:{}", srv.addr.port());
    let base = Config::new(addr, "tok", "n");

    match Client::connect(base.clone()).await {
        Err(Error::Connect { .. }) => {}
        other => panic!("a self-signed certificate must be rejected by default: {other:?}"),
    }
    for cfg in [
        Config {
            insecure_skip_verify: true,
            ..base.clone()
        },
        Config {
            root_certs: vec![cert],
            ..base.clone()
        },
    ] {
        let c = Client::connect(cfg).await.unwrap();
        c.ping().await.unwrap();
    }
}

#[tokio::test]
async fn tls_is_default_against_plaintext_server() {
    let mut srv = start_server(None, |_, _| Some(vec![])).await;
    let cfg = Config {
        connect_timeout: Duration::from_secs(2),
        ..Config::new(srv.addr.to_string(), "tok", "n")
    };
    let e = Client::connect(cfg).await.unwrap_err().to_string();
    assert!(e.contains("Config.plaintext"), "{e}");
    assert!(
        srv.auths.try_recv().is_err(),
        "the API key reached a plaintext server"
    );
}

#[tokio::test]
async fn oversized_frame_discards_connection() {
    let srv = start_server(None, |n, _| {
        if n == 1 {
            let mut hdr = fr(OP_PONG, vec![]);
            hdr[27] = 0x7f;
            Some(vec![hdr])
        } else {
            Some(vec![fr(OP_PONG, vec![])])
        }
    })
    .await;
    let c = connect(&srv).await;
    assert!(matches!(c.ping().await, Err(Error::FrameTooLarge { .. })));
    c.ping().await.unwrap();
    assert_eq!(
        srv.conns.load(Ordering::SeqCst),
        2,
        "the desynced connection was reused"
    );
}

fn hit_frames(n: usize) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            fr(
                OP_RESULT,
                search_hit(i as u64, 1.0, 0, "uuid", "0123456789abcdef"),
            )
        })
        .collect();
    out.push(fr(OP_RESULT_END, vec![0; 10]));
    out
}

#[tokio::test]
async fn search_stops_at_requested_limit() {
    let srv = start_server(None, |_, _| Some(hit_frames(3))).await;
    let c = connect(&srv).await;
    let q = |limit| SearchRequest {
        terms: vec![1],
        limit,
        ..SearchRequest::default()
    };
    c.search(&q(3)).await.unwrap();
    let e = c.search(&q(2)).await.unwrap_err().to_string();
    assert!(e.contains("more than the 2 results"), "{e}");
}

#[tokio::test]
async fn search_without_limit_has_hard_maximum() {
    let srv = start_server(None, |_, _| Some(hit_frames(MAX_RESULT_HITS + 1))).await;
    let c = connect(&srv).await;
    let q = SearchRequest {
        terms: vec![1],
        ..SearchRequest::default()
    };
    assert!(c.search(&q).await.is_err());
    assert_eq!(hit_cap(0), MAX_RESULT_HITS);
    assert_eq!(hit_cap(5), 5);
    assert_eq!(hit_cap(u32::MAX), MAX_RESULT_HITS);
}

#[tokio::test]
async fn recall_stops_at_limit() {
    let srv = start_server(None, |_, _| {
        let mut out: Vec<Vec<u8>> = (0..3)
            .map(|i| fr(OP_RESULT, recall_hit(i, 0, 1, "uuid", "0123456789abcdef")))
            .collect();
        out.push(fr(OP_RESULT_END, recall_end(0, 1, 0, 0, 0, 0)));
        Some(out)
    })
    .await;
    let c = connect(&srv).await;
    let req = RecallRequest {
        cues: vec![Cue::Reference(r("doc", "a"))],
        limit: 2,
        ..RecallRequest::default()
    };
    let e = c.recall(&req).await.unwrap_err().to_string();
    assert!(e.contains("more than the 2 results"), "{e}");
}

#[tokio::test]
async fn predict_stops_at_hard_maximum() {
    let srv = start_server(None, |_, _| {
        Some(
            (0..=MAX_RESULT_HITS)
                .map(|_| fr(OP_RESULT, predict_hit(1, 4, 0.0, "s", "x")))
                .collect(),
        )
    })
    .await;
    let c = connect(&srv).await;
    let req = PredictShareRequest {
        cues: vec![r("s", "x")],
        ..PredictShareRequest::default()
    };
    let e = c.predict_share(&req).await.unwrap_err().to_string();
    assert!(e.contains("more than the"), "{e}");
}

#[tokio::test]
async fn unexpected_op_drops_the_response() {
    let srv = start_server(None, |_, _| Some(vec![fr(0x39, vec![1])])).await;
    let c = connect(&srv).await;
    let req = RecallRequest {
        cues: vec![Cue::terms(vec![1])],
        ..RecallRequest::default()
    };
    let e = c.recall(&req).await.unwrap_err().to_string();
    assert!(e.contains("unexpected response op"), "{e}");
}

#[tokio::test]
async fn cancelled_request_is_not_pooled() {
    let srv = start_server(None, |n, _| {
        if n == 1 {
            Some(vec![])
        } else {
            Some(vec![fr(OP_PONG, vec![])])
        }
    })
    .await;
    let c = connect(&srv).await;
    let stalled = tokio::time::timeout(Duration::from_millis(100), c.ping()).await;
    assert!(stalled.is_err(), "the stalled request must not complete");
    c.ping().await.unwrap();
    assert_eq!(
        srv.conns.load(Ordering::SeqCst),
        2,
        "the interrupted connection was pooled"
    );
}

#[tokio::test]
async fn cancelled_stream_is_interrupted() {
    let srv = start_server(None, |_, _| Some(vec![])).await;
    let c = connect(&srv).await;
    let q = SearchRequest {
        terms: vec![1],
        ..SearchRequest::default()
    };
    assert!(
        tokio::time::timeout(Duration::from_millis(100), c.search(&q))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn silent_peer_hits_the_connect_timeout() {
    let ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cfg = Config {
        plaintext: true,
        connect_timeout: Duration::from_millis(150),
        ..Config::new(ln.local_addr().unwrap().to_string(), "tok", "n")
    };
    match Client::connect(cfg).await {
        Err(Error::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::TimedOut),
        other => panic!("{other:?}"),
    }
}

#[test]
fn config_and_client_never_print_the_token() {
    let cfg = Config::new("h:1", SECRET, "n");
    let outs = [
        format!("{cfg}"),
        format!("{cfg:?}"),
        format!("{cfg:#?}"),
        format!("{:?}", Some(&cfg)),
    ];
    for o in &outs {
        assert!(
            !o.contains(SECRET) && !o.contains("supersecret"),
            "leak: {o}"
        );
        assert!(o.contains("arb_…redacted"), "{o}");
    }
    assert!(!format!("{}", Config::new("h:1", "", "")).contains("redacted"));
}

#[tokio::test]
async fn client_debug_never_prints_the_token() {
    let srv = start_server(None, |_, _| Some(vec![])).await;
    let c = Client::connect(Config {
        plaintext: true,
        ..Config::new(srv.addr.to_string(), SECRET, "n")
    })
    .await
    .unwrap();
    let o = format!("{c:?} {c:#?}");
    assert!(!o.contains(SECRET), "{o}");
}

#[tokio::test]
async fn server_error_message_is_sanitized() {
    let long = "x".repeat(2000);
    let srv = start_server(None, move |_, req| {
        Some(vec![if req.op == OP_FLUSH {
            fr(OP_ERROR, long.clone().into_bytes())
        } else {
            fr(OP_ERROR, b"bad\x1b[31m\r\nfake log line\x00\x7f".to_vec())
        }])
    })
    .await;
    let c = connect(&srv).await;
    match c.flush().await {
        Err(Error::Server(se)) => assert_eq!(se.message.len(), 512),
        other => panic!("{other:?}"),
    }
    match c.ping().await {
        Err(Error::Server(se)) => assert_eq!(se.message, "bad?[31m??fake log line??"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn sanitize_handles_invalid_utf8() {
    assert_eq!(sanitize_server_message(b"a\xffb\xc3"), "a?b?");
    assert_eq!(
        sanitize_server_message("caf\u{e9}\u{85}".as_bytes()),
        "caf\u{e9}?"
    );
    assert_eq!(sanitize_server_message("\u{fffd}".as_bytes()), "?");
    // A cut inside a multi-byte character becomes `?`, never a panic.
    let mut s = "x".repeat(511).into_bytes();
    s.extend("\u{e9}".as_bytes());
    assert_eq!(sanitize_server_message(&s).len(), 512);
}

// ---- mock ----

fn block_on<F: Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(f)
}

async fn app_logic<C: ArborClient>(c: &C) -> Result<bool> {
    let hit = c
        .upsert_atom(&UpsertRequest {
            ref_id: b"x".to_vec(),
            episode: 1,
            ..UpsertRequest::default()
        })
        .await?;
    Ok(hit.fired)
}

#[test]
fn mock_client() {
    let m = MockClient::default();
    assert!(block_on(app_logic(&m)).unwrap());
    block_on(m.ping()).unwrap();
    assert_eq!(block_on(m.observe_status(1)).unwrap(), KeyStatus::default());
    let res = block_on(m.predict_share(&PredictShareRequest::default())).unwrap();
    assert_eq!(res.status, PredictStatus::NoInformation);

    let m = MockClient {
        search_fn: Some(Box::new(|req| {
            Ok(SearchResult {
                hits: vec![SearchHit {
                    ref_type: "product".into(),
                    ref_id: req.limit.to_le_bytes().to_vec(),
                    score: 1.0,
                    fired: false,
                }],
                ..SearchResult::default()
            })
        })),
        flush_fn: Some(Box::new(|| Err(Error::Closed))),
        ..MockClient::default()
    };
    let res = block_on(m.search(&SearchRequest {
        limit: 7,
        ..SearchRequest::default()
    }))
    .unwrap();
    assert_eq!(res.hits[0].ref_id, 7u32.to_le_bytes());
    assert!(matches!(block_on(m.flush()), Err(Error::Closed)));
}
