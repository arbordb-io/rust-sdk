//! Round trip against a running server. Skipped unless ARBOR_IT_ADDR is set:
//!
//!   ARBOR_IT_ADDR=127.0.0.1:7474 ARBOR_IT_TOKEN=arb_... [ARBOR_IT_NAMESPACE=default] [ARBOR_IT_TLS=1] \
//!     cargo test --test live -- --nocapture
//!
//! The connection is plaintext unless ARBOR_IT_TLS is set. Each run writes into its own isolation
//! key, so reruns do not see earlier runs' references.

use arbordb_rust_sdk::{
    hash_isolation_key, query_terms, tokenize, Client, Config, Cue, DeleteRequest, LearnRequest,
    PredictShareRequest, RecallRequest, Ref, SearchRequest, UpsertRequest,
};

#[tokio::test]
async fn live_round_trip() {
    let Ok(addr) = std::env::var("ARBOR_IT_ADDR") else {
        eprintln!("ARBOR_IT_ADDR not set; skipping the live round trip");
        return;
    };
    let token = std::env::var("ARBOR_IT_TOKEN").unwrap_or_default();
    let ns = std::env::var("ARBOR_IT_NAMESPACE").unwrap_or_else(|_| "default".into());
    let mut cfg = Config::new(addr, token, ns);
    cfg.plaintext = std::env::var("ARBOR_IT_TLS").is_err();
    let c = Client::connect(cfg).await.expect("connect");
    c.ping().await.expect("ping");

    let run = format!(
        "it-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let iso = hash_isolation_key(run.as_bytes());
    let items = [
        ("ticket", "refund requested for a failed charge"),
        ("product", "annual plan with invoice billing"),
        ("event", "payment declined at checkout"),
    ];
    for (t, text) in items {
        let res = c
            .upsert_atom(&UpsertRequest {
                ref_type: t.into(),
                ref_id: format!("{run}-{t}").into_bytes(),
                sparse: tokenize(text),
                isolation_key: iso,
                ..UpsertRequest::default()
            })
            .await
            .expect("upsert");
        assert!(!res.fired);
    }
    c.flush().await.expect("flush");

    let found = c
        .search(&SearchRequest {
            terms: query_terms("refund charge"),
            isolation_key: iso,
            ..SearchRequest::default()
        })
        .await
        .expect("search");
    assert!(found.hits.iter().any(|h| h.ref_type == "ticket"));

    let rec = c
        .recall(&RecallRequest {
            cues: vec![
                Cue::terms(query_terms("payment failed")),
                Cue::Reference(Ref::new("ticket", format!("{run}-ticket").into_bytes())),
            ],
            isolation_key: iso,
            new_episode: true,
            ..RecallRequest::default()
        })
        .await
        .expect("recall");
    assert_ne!(rec.episode_id, 0);

    c.learn(&LearnRequest {
        episode: rec.episode_id,
        reward: Some(1.0),
        drew_on: vec![Ref::new("event", format!("{run}-event").into_bytes())],
        close: true,
        ..LearnRequest::default()
    })
    .await
    .expect("learn");

    let status = c.observe_status(iso).await.expect("observe_status");
    eprintln!("key status: {status:?}");
    let pred = c
        .predict_share(&PredictShareRequest {
            cues: vec![Ref::new("ticket", format!("{run}-ticket").into_bytes())],
            isolation_key: iso,
            ..PredictShareRequest::default()
        })
        .await
        .expect("predict_share");
    eprintln!("prediction: {}", pred.status);

    for (t, _) in items {
        c.delete(&DeleteRequest {
            ref_type: t.into(),
            ref_id: format!("{run}-{t}").into_bytes(),
            isolation_key: iso,
        })
        .await
        .expect("delete");
    }
}
