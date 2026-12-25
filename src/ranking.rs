use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fmt;
use std::num::NonZeroUsize;
use std::num::ParseFloatError;
use std::path::PathBuf;
use std::str::FromStr;

use crate::embedding::{NormalizedEmbedding, dot_product};
use crate::index::{IndexSnapshot, SearchRoot};
use crate::timing::{Phase, TimingRecorder};

pub(crate) const DEFAULT_TEXT_THRESHOLD: SimilarityThreshold = SimilarityThreshold(0.25);
pub(crate) const DEFAULT_IMAGE_THRESHOLD: SimilarityThreshold = SimilarityThreshold(0.60);

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "f32", into = "f32")]
pub(crate) struct SimilarityThreshold(f32);

#[derive(Debug, thiserror::Error)]
pub(crate) enum SimilarityThresholdError {
    #[error("invalid threshold: {0}")]
    Parse(#[from] ParseFloatError),
    #[error("threshold must be between -1.0 and 1.0")]
    OutOfRange,
}

impl SimilarityThreshold {
    pub(crate) fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for SimilarityThreshold {
    type Error = SimilarityThresholdError;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        if (-1.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(SimilarityThresholdError::OutOfRange)
        }
    }
}

impl From<SimilarityThreshold> for f32 {
    fn from(threshold: SimilarityThreshold) -> Self {
        threshold.get()
    }
}

impl FromStr for SimilarityThreshold {
    type Err = SimilarityThresholdError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::try_from(value.parse::<f32>()?)
    }
}

impl fmt::Display for SimilarityThreshold {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct SearchResult {
    pub(crate) score: f32,
    pub(crate) path: PathBuf,
}

#[derive(Debug)]
pub(crate) enum Ranking {
    Matches(Vec<SearchResult>),
    NoMatch { closest: Option<SearchResult> },
}

impl Ranking {
    pub(crate) fn matches(&self) -> &[SearchResult] {
        match self {
            Self::Matches(results) => results,
            Self::NoMatch { .. } => &[],
        }
    }
}

pub(crate) struct Ranker<'a> {
    query_embedding: &'a NormalizedEmbedding,
    top: NonZeroUsize,
    threshold: SimilarityThreshold,
}

#[derive(Debug)]
struct Score(f32);

impl PartialEq for Score {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for Score {}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl<'a> Ranker<'a> {
    pub(crate) fn new(
        query_embedding: &'a NormalizedEmbedding,
        top: NonZeroUsize,
        threshold: SimilarityThreshold,
    ) -> Self {
        Self {
            query_embedding,
            top,
            threshold,
        }
    }

    /// Scores every image, filters weak matches, and returns a deterministic top-K ranking.
    ///
    /// Score ties are resolved by path so repeated searches over the same index produce stable
    /// output.
    pub(crate) fn rank(
        &self,
        root: &SearchRoot,
        images: &IndexSnapshot,
        excluded_row: Option<usize>,
        timing: &mut TimingRecorder,
    ) -> Ranking {
        let top = self.top.get();
        let threshold = self.threshold.get();
        let mut heap = BinaryHeap::with_capacity(top.min(images.len()));
        let mut closest = None;
        for row in 0..images.len() {
            if Some(row) == excluded_row {
                continue;
            }
            let scoring_started = timing.start();
            let score = dot_product(self.query_embedding.as_array(), images.embedding(row));
            timing.record(Phase::SimilarityScoring, scoring_started);
            // The smallest pair is the best candidate, including path ties.
            let candidate = (Reverse(Score(score)), images.relative_path(row));
            if score < threshold {
                if heap.is_empty() && closest.as_ref().is_none_or(|best| candidate < *best) {
                    closest = Some(candidate);
                }
                continue;
            }

            let selection_started = timing.start();
            if heap.len() < top {
                heap.push(candidate);
            } else if let Some(mut worst) = heap.peek_mut()
                && candidate < *worst
            {
                *worst = candidate;
            }
            timing.record(Phase::TopKSelection, selection_started);
        }

        let selection_started = timing.start();
        let to_result = |(Reverse(Score(score)), relative_path)| SearchResult {
            score,
            path: root.display_image_path(relative_path),
        };
        let ranking = if heap.is_empty() {
            Ranking::NoMatch {
                closest: closest.map(to_result),
            }
        } else {
            let mut selected = heap.into_vec();
            selected.sort_unstable();
            Ranking::Matches(selected.into_iter().map(to_result).collect())
        };
        timing.record(Phase::TopKSelection, selection_started);
        ranking
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::embedding::EMBEDDING_DIM;

    fn embedding(first: f32, second: f32) -> NormalizedEmbedding {
        let mut values = vec![0.0; EMBEDDING_DIM];
        values[0] = first;
        values[1] = second;
        NormalizedEmbedding::from_model_output(values).unwrap()
    }

    fn top(count: usize) -> NonZeroUsize {
        NonZeroUsize::new(count).unwrap()
    }

    fn threshold(value: f32) -> SimilarityThreshold {
        SimilarityThreshold::try_from(value).unwrap()
    }

    #[test]
    fn threshold_accepts_the_full_cosine_range() {
        assert_eq!("-1".parse::<SimilarityThreshold>().unwrap().get(), -1.0);
        assert_eq!("1".parse::<SimilarityThreshold>().unwrap().get(), 1.0);
        assert!("-1.01".parse::<SimilarityThreshold>().is_err());
        assert!("1.01".parse::<SimilarityThreshold>().is_err());
        assert!("NaN".parse::<SimilarityThreshold>().is_err());
    }

    #[test]
    fn cosine_similarity_is_dot_product() {
        let left = embedding(0.6, 0.8);
        let right = embedding(0.8, 0.6);

        assert_eq!(dot_product(left.as_array(), right.as_array()), 0.96000004);
    }

    #[test]
    fn ranking_filters_sorts_and_truncates() {
        let query = embedding(1.0, 0.0);
        let ranker = Ranker::new(&query, top(2), threshold(0.5));
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let root = SearchRoot::resolve(Path::new(".")).unwrap();
        let results = ranker.rank(
            &root,
            &IndexSnapshot::from_test_images(vec![
                (
                    PathBuf::from("b.jpg"),
                    embedding(0.7, (1.0_f32 - 0.7_f32.powi(2)).sqrt()),
                ),
                (
                    PathBuf::from("a.jpg"),
                    embedding(0.9, (1.0_f32 - 0.9_f32.powi(2)).sqrt()),
                ),
                (
                    PathBuf::from("c.jpg"),
                    embedding(0.4, (1.0_f32 - 0.4_f32.powi(2)).sqrt()),
                ),
            ]),
            None,
            &mut timing,
        );

        let results = results.matches();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, Path::new(".").join("a.jpg"));
        assert_eq!(results[1].path, Path::new(".").join("b.jpg"));
    }

    #[test]
    fn bounded_heap_preserves_path_ascending_tie_breaking() {
        let query = embedding(1.0, 0.0);
        let tied = embedding(1.0, 0.0);
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let root = SearchRoot::resolve(Path::new(".")).unwrap();

        let results = Ranker::new(&query, top(2), threshold(-1.0)).rank(
            &root,
            &IndexSnapshot::from_test_images(vec![
                (PathBuf::from("a/x.jpg"), tied.clone()),
                (PathBuf::from("a.jpg"), tied.clone()),
                (PathBuf::from("b.jpg"), tied),
            ]),
            None,
            &mut timing,
        );

        let results = results.matches();
        assert_eq!(results[0].path, Path::new(".").join("a/x.jpg"));
        assert_eq!(results[1].path, Path::new(".").join("a.jpg"));
    }

    #[test]
    fn maximum_top_handles_tiny_and_empty_corpora() {
        let query = embedding(1.0, 0.0);
        let ranker = Ranker::new(&query, NonZeroUsize::MAX, threshold(0.5));
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let root = SearchRoot::resolve(Path::new(".")).unwrap();
        let results = ranker.rank(
            &root,
            &IndexSnapshot::from_test_images(vec![
                (PathBuf::from("weaker.jpg"), embedding(0.6, 0.8)),
                (PathBuf::from("best.jpg"), embedding(1.0, 0.0)),
                (PathBuf::from("excluded.jpg"), embedding(0.0, 1.0)),
            ]),
            None,
            &mut timing,
        );

        let results = results.matches();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, Path::new(".").join("best.jpg"));
        assert_eq!(results[1].path, Path::new(".").join("weaker.jpg"));
        assert!(matches!(
            ranker.rank(&root, &IndexSnapshot::default(), None, &mut timing),
            Ranking::NoMatch { closest: None }
        ));
    }

    #[test]
    fn closest_skips_query_and_breaks_score_ties_by_path() {
        let query = embedding(1.0, 0.0);
        let images = IndexSnapshot::from_test_images(vec![
            ("a.jpg".into(), embedding(0.6, 0.8)),
            ("a/x.jpg".into(), embedding(0.6, 0.8)),
            ("b.jpg".into(), embedding(0.0, 1.0)),
            ("query.jpg".into(), embedding(1.0, 0.0)),
        ]);
        let root = SearchRoot::resolve(Path::new(".")).unwrap();
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let ranking =
            Ranker::new(&query, top(1), threshold(0.9)).rank(&root, &images, Some(3), &mut timing);
        let Ranking::NoMatch {
            closest: Some(result),
        } = ranking
        else {
            panic!("expected a closest candidate");
        };
        assert_eq!(result.path, Path::new("./a/x.jpg"));
        assert_eq!(result.score, 0.6);
    }

    #[test]
    fn threshold_is_inclusive_at_the_boundary() {
        let query = embedding(1.0, 0.0);
        let images = IndexSnapshot::from_test_images(vec![(
            PathBuf::from("boundary.jpg"),
            embedding(0.5, 3.0_f32.sqrt() / 2.0),
        )]);
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let root = SearchRoot::resolve(Path::new(".")).unwrap();

        let accepted =
            Ranker::new(&query, top(1), threshold(0.5)).rank(&root, &images, None, &mut timing);
        let rejected = Ranker::new(&query, top(1), threshold(0.500_001)).rank(
            &root,
            &images,
            None,
            &mut timing,
        );

        assert_eq!(accepted.matches().len(), 1);
        assert!(matches!(rejected, Ranking::NoMatch { closest: Some(_) }));
    }

    fn rank_full_sort(
        root: &SearchRoot,
        query: &NormalizedEmbedding,
        images: &IndexSnapshot,
        top: usize,
        threshold: f32,
    ) -> Vec<SearchResult> {
        let mut results = (0..images.len())
            .filter_map(|row| {
                let score = dot_product(query.as_array(), images.embedding(row));
                (score >= threshold).then(|| SearchResult {
                    score,
                    path: root.display_image_path(images.relative_path(row)),
                })
            })
            .collect::<Vec<_>>();
        results.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.path.cmp(&right.path))
        });
        results.truncate(top);
        results
    }

    fn synthetic_images(count: usize) -> IndexSnapshot {
        IndexSnapshot::from_test_images(
            (0..count)
                .map(|index| {
                    let bucket = i32::try_from(index % 2_001).unwrap() - 1_000;
                    let first = f32::from(i16::try_from(bucket).unwrap()) / 1_000.0;
                    let second = (1.0 - first * first).max(0.0).sqrt();
                    (
                        PathBuf::from(format!("image-{index:06}.jpg")),
                        embedding(first, second),
                    )
                })
                .collect(),
        )
    }

    fn percentile(durations: &mut [Duration], percentile: usize) -> Duration {
        durations.sort_unstable();
        let position = durations
            .len()
            .saturating_mul(percentile)
            .div_ceil(100)
            .saturating_sub(1)
            .min(durations.len() - 1);
        durations[position]
    }

    /// Run with `cargo test ranking_selection_matrix -- --ignored --nocapture`.
    /// Set `VISIONGREP_RANKING_SAMPLES=21` when a meaningful p95 is required.
    #[test]
    #[ignore = "measurement harness for deterministic ranking selection"]
    fn ranking_selection_matrix() {
        let samples = std::env::var("VISIONGREP_RANKING_SAMPLES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(5)
            .max(1);
        let query = embedding(1.0, 0.0);
        let root = SearchRoot::resolve(Path::new(".")).unwrap();
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        for corpus_size in [10_000, 100_000] {
            let images = synthetic_images(corpus_size);
            for threshold in [DEFAULT_TEXT_THRESHOLD.get(), -1.0] {
                for top in [5, 10, 100] {
                    let expected = rank_full_sort(&root, &query, &images, top, threshold);
                    let ranker = Ranker::new(
                        &query,
                        NonZeroUsize::new(top).unwrap(),
                        SimilarityThreshold::try_from(threshold).unwrap(),
                    );
                    let ranking = ranker.rank(&root, &images, None, &mut timing);
                    let actual = ranking.matches();
                    assert_eq!(actual.len(), expected.len());
                    for (actual, expected) in actual.iter().zip(&expected) {
                        assert_eq!(actual.path, expected.path);
                        assert_eq!(actual.score.to_bits(), expected.score.to_bits());
                    }

                    let mut full_sort = Vec::with_capacity(samples);
                    let mut bounded_heap = Vec::with_capacity(samples);
                    for _ in 0..samples {
                        let started = Instant::now();
                        std::hint::black_box(rank_full_sort(
                            &root, &query, &images, top, threshold,
                        ));
                        full_sort.push(started.elapsed());

                        let started = Instant::now();
                        std::hint::black_box(ranker.rank(&root, &images, None, &mut timing));
                        bounded_heap.push(started.elapsed());
                    }
                    let full_sort_median = percentile(&mut full_sort.clone(), 50);
                    let heap_median = percentile(&mut bounded_heap.clone(), 50);
                    let report = serde_json::json!({
                        "schema_version": 1,
                        "corpus_size": corpus_size,
                        "threshold": threshold,
                        "top": top,
                        "samples": samples,
                        "full_sort_median_ms": full_sort_median.as_secs_f64() * 1_000.0,
                        "bounded_heap_median_ms": heap_median.as_secs_f64() * 1_000.0,
                        "median_speedup": full_sort_median.as_secs_f64() / heap_median.as_secs_f64(),
                        "full_sort_p95_ms": (samples >= 20).then(|| percentile(&mut full_sort, 95).as_secs_f64() * 1_000.0),
                        "bounded_heap_p95_ms": (samples >= 20).then(|| percentile(&mut bounded_heap, 95).as_secs_f64() * 1_000.0),
                    });
                    println!("{report}");
                }
            }
        }
    }
}
