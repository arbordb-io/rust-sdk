//! ARBOR_ADDR=<slug>.instances.arbordb.io:7474 ARBOR_API_KEY=arb_... cargo run --example quickstart

use arbordb_rust_sdk::{
    query_terms, tokenize, Client, Config, Cue, LearnRequest, PredictShareRequest, PredictStatus,
    RecallRequest, Ref, SearchRequest, UpsertRequest,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::connect(Config::new(
        std::env::var("ARBOR_ADDR")?,
        std::env::var("ARBOR_API_KEY")?,
        "support",
    ))
    .await?;

    let items = [
        ("ticket", "T-1042", "Refund requested for a failed charge."),
        ("product", "plan-annual", "Annual plan, billed by invoice."),
    ];
    for (ref_type, id, text) in items {
        client
            .upsert_atom(&UpsertRequest {
                ref_type: ref_type.into(),
                ref_id: id.into(),
                sparse: tokenize(text),
                ..UpsertRequest::default()
            })
            .await?;
    }

    let found = client
        .search(&SearchRequest {
            terms: query_terms("refund"),
            limit: 5,
            ..SearchRequest::default()
        })
        .await?;
    for hit in &found.hits {
        println!(
            "search: {}/{} score={:.3}",
            hit.ref_type,
            String::from_utf8_lossy(&hit.ref_id),
            hit.score
        );
    }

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
        println!(
            "recall: {}/{} learned={}",
            hit.ref_type,
            String::from_utf8_lossy(&hit.ref_id),
            hit.learned
        );
    }

    client
        .learn(&LearnRequest {
            episode: rec.episode_id,
            drew_on: vec![Ref::new("product", "plan-annual")],
            reward: Some(1.0),
            close: true,
            ..LearnRequest::default()
        })
        .await?;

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
        (status, _) => println!("no prediction: {status}"),
    }
    Ok(())
}
