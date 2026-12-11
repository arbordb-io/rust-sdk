use std::future::Future;

use crate::client::ArborClient;
use crate::error::Result;
use crate::learn::{LearnReport, LearnRequest};
use crate::predict::{KeyStatus, PredictShareRequest, PredictShareResult, PredictStatus};
use crate::recall::{LearningOutcome, RecallLearning, RecallRequest, RecallResult};
use crate::search::{SearchRequest, SearchResult};
use crate::write::{DeleteRequest, UpsertRequest, UpsertResult};

type Handler<Req, Res> = Box<dyn Fn(&Req) -> Result<Res> + Send + Sync>;

/// An [`ArborClient`] for unit tests. A handler left as `None` returns an empty result.
///
/// Without `upsert_fn`, an upsert reports `fired` when the request carries an episode.
#[derive(Default)]
pub struct MockClient {
    /// Handler for `ping`.
    pub ping_fn: Option<Box<dyn Fn() -> Result<()> + Send + Sync>>,
    /// Handler for `flush`.
    pub flush_fn: Option<Box<dyn Fn() -> Result<()> + Send + Sync>>,
    /// Handler for `upsert_atom`.
    pub upsert_fn: Option<Handler<UpsertRequest, UpsertResult>>,
    /// Handler for `delete`.
    pub delete_fn: Option<Handler<DeleteRequest, ()>>,
    /// Handler for `search`.
    pub search_fn: Option<Handler<SearchRequest, SearchResult>>,
    /// Handler for `recall`.
    pub recall_fn: Option<Handler<RecallRequest, RecallResult>>,
    /// Handler for `learn`.
    pub learn_fn: Option<Handler<LearnRequest, LearnReport>>,
    /// Handler for `predict_share`.
    pub predict_share_fn: Option<Handler<PredictShareRequest, PredictShareResult>>,
    /// Handler for `observe_status`.
    pub observe_status_fn: Option<Box<dyn Fn(u64) -> Result<KeyStatus> + Send + Sync>>,
}

impl ArborClient for MockClient {
    fn ping(&self) -> impl Future<Output = Result<()>> + Send {
        let r = self.ping_fn.as_ref().map_or(Ok(()), |f| f());
        async move { r }
    }
    fn flush(&self) -> impl Future<Output = Result<()>> + Send {
        let r = self.flush_fn.as_ref().map_or(Ok(()), |f| f());
        async move { r }
    }
    fn upsert_atom(
        &self,
        req: &UpsertRequest,
    ) -> impl Future<Output = Result<UpsertResult>> + Send {
        let r = match &self.upsert_fn {
            Some(f) => f(req),
            None => Ok(UpsertResult {
                fired: req.episode != 0,
            }),
        };
        async move { r }
    }
    fn delete(&self, req: &DeleteRequest) -> impl Future<Output = Result<()>> + Send {
        let r = self.delete_fn.as_ref().map_or(Ok(()), |f| f(req));
        async move { r }
    }
    fn search(&self, req: &SearchRequest) -> impl Future<Output = Result<SearchResult>> + Send {
        let r = self
            .search_fn
            .as_ref()
            .map_or_else(|| Ok(SearchResult::default()), |f| f(req));
        async move { r }
    }
    fn recall(&self, req: &RecallRequest) -> impl Future<Output = Result<RecallResult>> + Send {
        let r = self.recall_fn.as_ref().map_or_else(
            || {
                Ok(RecallResult {
                    hits: Vec::new(),
                    episode_id: req.episode,
                    learning: RecallLearning {
                        outcome: LearningOutcome::Absent,
                        carried: 0,
                        generated: 0,
                        generated_cues: 0,
                        capped: false,
                    },
                })
            },
            |f| f(req),
        );
        async move { r }
    }
    fn learn(&self, req: &LearnRequest) -> impl Future<Output = Result<LearnReport>> + Send {
        let r = self
            .learn_fn
            .as_ref()
            .map_or_else(|| Ok(LearnReport::default()), |f| f(req));
        async move { r }
    }
    fn predict_share(
        &self,
        req: &PredictShareRequest,
    ) -> impl Future<Output = Result<PredictShareResult>> + Send {
        let r = self.predict_share_fn.as_ref().map_or_else(
            || {
                Ok(PredictShareResult {
                    status: PredictStatus::NoInformation,
                    hits: Vec::new(),
                    generation: 0,
                    unresolved: 0,
                    capped: false,
                    truncated: false,
                })
            },
            |f| f(req),
        );
        async move { r }
    }
    fn observe_status(&self, isolation_key: u64) -> impl Future<Output = Result<KeyStatus>> + Send {
        let r = self
            .observe_status_fn
            .as_ref()
            .map_or_else(|| Ok(KeyStatus::default()), |f| f(isolation_key));
        async move { r }
    }
}
