# ArborDB Rust SDK

The Rust client for ArborDB. Store references to your own things (a type and an id) with their
features, then:

- **Search** them by likeness: keyword, vector, or both combined.
- **Recall** references related to all of your cues together, in context, based on what the
  engine has learned from use.
- **Learn** from use: tell the engine which results you actually used, and how it went.
- **Predict** which references are likely to come next given the ones in play.

## Install

Add the crate and tokio to `Cargo.toml`:

```toml
[dependencies]
arbordb-rust-sdk = { path = "../arbordb-rust-sdk" } # not yet published to crates.io
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

## Example

```rust
use arbordb_rust_sdk::{
    query_terms, tokenize, Client, Config, Cue, LearnRequest, PredictShareRequest, PredictStatus,
    RecallRequest, Ref, SearchRequest, UpsertRequest,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // One client per process and namespace: it pools connections. TLS is on by default.
    let client = Client::connect(Config::new(
        std::env::var("ARBOR_ADDR")?, // <slug>.instances.arbordb.io:7474
        std::env::var("ARBOR_API_KEY")?,
        "support",
    ))
    .await?;

    // Upsert: store a reference with its features. Re-upserting it updates it.
    for (ref_type, id, text) in [
        ("ticket", "T-1042", "Refund requested for a failed charge."),
        ("product", "plan-annual", "Annual plan, billed by invoice."),
    ] {
        client
            .upsert_atom(&UpsertRequest {
                ref_type: ref_type.into(),
                ref_id: id.into(),
                sparse: tokenize(text),
                ..UpsertRequest::default()
            })
            .await?;
    }

    // Search: a keyword lookup. Add an embedding for vector or combined search.
    let found = client
        .search(&SearchRequest {
            terms: query_terms("refund"),
            limit: 5,
            ..SearchRequest::default()
        })
        .await?;
    for hit in &found.hits {
        println!("search: {}/{} score={:.3}", hit.ref_type, String::from_utf8_lossy(&hit.ref_id), hit.score);
    }

    // Recall: everything in play at once, in a fresh episode so it can learn.
    let rec = client
        .recall(&RecallRequest {
            cues: vec![
                Cue::terms(query_terms("refund for a failed charge")),
                Cue::Reference(Ref::new("ticket", "T-1042")),
            ],
            limit: 10,
            new_episode: true,
            ..RecallRequest::default()
        })
        .await?;
    for hit in &rec.hits {
        println!("recall: {}/{} learned={}", hit.ref_type, String::from_utf8_lossy(&hit.ref_id), hit.learned);
    }

    // Learn: name what you actually used, say how it went, and close the episode.
    client
        .learn(&LearnRequest {
            episode: rec.episode_id,
            drew_on: vec![Ref::new("product", "plan-annual")],
            reward: Some(1.0),
            close: true,
            ..LearnRequest::default()
        })
        .await?;

    // Predict: which references are likely to come next, given the ones in play.
    let p = client
        .predict_share(&PredictShareRequest {
            cues: vec![Ref::new("ticket", "T-1042")],
            ..PredictShareRequest::default()
        })
        .await?;
    match (p.status, p.hits.first()) {
        (PredictStatus::Answered, Some(h)) => println!(
            "likely next: {}/{} (share {:.2})",
            h.ref_type,
            String::from_utf8_lossy(&h.ref_id),
            h.share
        ),
        (status, _) => println!("no prediction: {status}"), // ambiguous, no-information, ...
    }
    Ok(())
}
```

Recall is always contextual: learned results come first, then what the cues found directly. A new
namespace has nothing learned yet, so recall starts by returning what the cues find, and improves
as you teach it.

Prediction shares are each hit's relative part of the answer: shares of the full answer sum to 1
(returned hits sum to less when the answer is truncated). They are not calibrated; do not compare
them across predictions. A prediction may decline (ambiguous, or no information), and it costs
more than recall.

## Connecting

TLS is on by default and verifies the server against the public roots. `Config::root_certs` adds
trusted roots. `plaintext` and `insecure_skip_verify` are explicit opt-ins for local development;
neither is for production, and they cannot be combined. The API key is never printed by `Debug` or
`Display`.

## Testing your code

Write against the `ArborClient` trait and use `MockClient` in tests; set the handler fields you
care about, and the rest return empty results.

## Live tests

`cargo test --test live` skips itself unless `ARBOR_IT_ADDR` is set. Also set `ARBOR_IT_TOKEN`,
optionally `ARBOR_IT_NAMESPACE`, and `ARBOR_IT_TLS=1` for a TLS server.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
