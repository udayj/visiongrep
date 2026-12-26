use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fmt;
use std::num::NonZeroUsize;
use std::num::ParseFloatError;
use std::path::PathBuf;
use std::str::FromStr;

use crate::embedding::{EMBEDDING_DIM, NormalizedEmbedding, dot_product};
use crate::index::{IndexSnapshot, SearchRoot};
use crate::timing::{Phase, TimingRecorder};

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Thresholds {
    pub(crate) text: SimilarityThreshold,
    pub(crate) image: SimilarityThreshold,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            text: SimilarityThreshold(0.25),
            image: SimilarityThreshold(0.60),
        }
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct TermScores {
    pub(crate) image_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) text_score: Option<f32>,
}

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
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub(crate) terms: Option<TermScores>,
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
    references: &'a [NormalizedEmbedding],
    top: NonZeroUsize,
    threshold: SimilarityThreshold,
}

#[derive(Debug)]
// Raw term scores are output metadata and never break ties.
struct Score(f32, Option<TermScores>);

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

struct ImageScores {
    mean: f32,
    best: f32,
}

impl<'a> Ranker<'a> {
    pub(crate) fn new(
        references: &'a [NormalizedEmbedding],
        top: NonZeroUsize,
        threshold: SimilarityThreshold,
    ) -> Self {
        Self {
            references,
            top,
            threshold,
        }
    }

    fn similarities(&self, candidate: &[f32; EMBEDDING_DIM]) -> ImageScores {
        let mut sum = 0.0;
        let mut best = f32::NEG_INFINITY;
        for reference in self.references {
            let cosine = dot_product(reference.as_array(), candidate);
            sum += cosine;
            best = best.max(cosine);
        }
        // At most eight references, so the count is exactly representable.
        ImageScores {
            mean: sum / self.references.len() as f32,
            best,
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
        excluded_rows: &[usize],
        timing: &mut TimingRecorder,
    ) -> Ranking {
        let rows = (0..images.len()).filter(|&row| !excluded_rows.contains(&row));
        self.select(
            root,
            images,
            rows.map(|row| (row, images.embedding(row))),
            timing,
            Phase::SimilarityScoring,
            |candidate| {
                let ImageScores { mean, best } = self.similarities(candidate);
                let terms = (self.references.len() > 1).then_some(TermScores {
                    image_score: best,
                    text_score: None,
                });
                (Score(mean, terms), best >= self.threshold.get())
            },
        )
    }

    /// The ranker's embedding and threshold are the image term.
    pub(crate) fn rank_with_text(
        &self,
        text: &NormalizedEmbedding,
        text_threshold: SimilarityThreshold,
        root: &SearchRoot,
        images: &IndexSnapshot,
        excluded_rows: &[usize],
        timing: &mut TimingRecorder,
    ) -> Ranking {
        let started = timing.start();
        let rows = (0..images.len()).filter(|&row| !excluded_rows.contains(&row));
        let mut scores = Vec::with_capacity(images.len());
        for row in rows.clone() {
            let candidate = images.embedding(row);
            scores.push((
                self.similarities(candidate),
                dot_product(text.as_array(), candidate),
            ));
        }
        // Rejected candidates still define the distribution of each term.
        let image_scale = RobustScale::new(scores.iter().map(|(image, _)| image.mean).collect());
        let text_scale = RobustScale::new(scores.iter().map(|(_, text)| *text).collect());
        timing.record(Phase::SimilarityScoring, started);

        let evaluate = |(image, text): (ImageScores, f32)| {
            let accepted = image.best >= self.threshold.get() && text >= text_threshold.get();
            let score = image_scale.z(image.mean) + text_scale.z(text);
            let terms = TermScores {
                image_score: image.best,
                text_score: Some(text),
            };
            (Score(score, Some(terms)), accepted)
        };
        self.select(
            root,
            images,
            rows.zip(scores),
            timing,
            Phase::TopKSelection,
            evaluate,
        )
    }

    fn select<T>(
        &self,
        root: &SearchRoot,
        images: &IndexSnapshot,
        rows: impl Iterator<Item = (usize, T)>,
        timing: &mut TimingRecorder,
        evaluation_phase: Phase,
        mut evaluate: impl FnMut(T) -> (Score, bool),
    ) -> Ranking {
        let top = self.top.get();
        let mut heap = BinaryHeap::with_capacity(top.min(images.len()));
        let mut closest = None;
        for (row, input) in rows {
            let evaluation_started = timing.start();
            let (score, accepted) = evaluate(input);
            timing.record(evaluation_phase, evaluation_started);
            // The smallest pair is the best candidate, including path ties.
            let candidate = (Reverse(score), images.relative_path(row));
            if !accepted {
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
        let to_result = |(Reverse(Score(score, terms)), relative_path)| SearchResult {
            score,
            terms,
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

struct RobustScale {
    median: f32,
    scale: f32,
}

impl RobustScale {
    fn new(mut scores: Vec<f32>) -> Self {
        let center = median(&mut scores);
        for score in &mut scores {
            *score = (*score - center).abs();
        }
        Self {
            median: center,
            scale: 1.4826 * median(&mut scores),
        }
    }

    fn z(&self, score: f32) -> f32 {
        if self.scale == 0.0 {
            0.0
        } else {
            (score - self.median) / self.scale
        }
    }
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let len = values.len();
    let (lower, middle, _) = values.select_nth_unstable_by(len / 2, f32::total_cmp);
    if len.is_multiple_of(2)
        && let Some(left) = lower.iter().max_by(|a, b| a.total_cmp(b))
    {
        return left.midpoint(*middle);
    }
    *middle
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
        let query = [embedding(1.0, 0.0)];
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
            &[],
            &mut timing,
        );

        let results = results.matches();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, Path::new(".").join("a.jpg"));
        assert_eq!(results[1].path, Path::new(".").join("b.jpg"));
    }

    #[test]
    fn multiple_references_rank_by_mean_and_filter_by_best() {
        let root = SearchRoot::resolve(Path::new(".")).unwrap();
        let mut timing = TimingRecorder::new(true, crate::model::timing_metadata());
        let references = [embedding(1.0, 0.0), embedding(0.0, 1.0)];
        let images = IndexSnapshot::from_test_images(vec![
            ("a".into(), embedding(1.0, 0.0)),
            ("b".into(), embedding(0.0, 1.0)),
            ("balanced".into(), embedding(0.6, 0.8)),
            ("exact".into(), embedding(1.0, 0.0)),
            ("weak".into(), embedding(-0.8, 0.6)),
        ]);
        let ranker = Ranker::new(&references, top(5), threshold(0.8));
        let ranking = ranker.rank(&root, &images, &[0, 1], &mut timing);
        let results = ranking.matches();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, Path::new("./balanced"));
        assert!((results[0].score - 0.7).abs() < 1e-6);
        assert_eq!(results[0].terms.unwrap().image_score, 0.8);
        assert_eq!(results[1].path, Path::new("./exact"));
        assert_eq!(results[1].score, 0.5);
        assert_eq!(results[1].terms.unwrap().image_score, 1.0);
        assert_eq!(timing.phase_invocations(Phase::SimilarityScoring), 3);
    }

    #[test]
    fn bounded_heap_preserves_path_ascending_tie_breaking() {
        let query = [embedding(1.0, 0.0)];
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
            &[],
            &mut timing,
        );

        let results = results.matches();
        assert_eq!(results[0].path, Path::new(".").join("a/x.jpg"));
        assert_eq!(results[1].path, Path::new(".").join("a.jpg"));
    }

    #[test]
    fn maximum_top_handles_tiny_and_empty_corpora() {
        let query = [embedding(1.0, 0.0)];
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
            &[],
            &mut timing,
        );

        let results = results.matches();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, Path::new(".").join("best.jpg"));
        assert_eq!(results[1].path, Path::new(".").join("weaker.jpg"));
        assert!(matches!(
            ranker.rank(&root, &IndexSnapshot::default(), &[], &mut timing),
            Ranking::NoMatch { closest: None }
        ));
    }

    #[test]
    fn closest_skips_query_and_breaks_score_ties_by_path() {
        let query = [embedding(1.0, 0.0)];
        let images = IndexSnapshot::from_test_images(vec![
            ("a.jpg".into(), embedding(0.6, 0.8)),
            ("a/x.jpg".into(), embedding(0.6, 0.8)),
            ("b.jpg".into(), embedding(0.0, 1.0)),
            ("query.jpg".into(), embedding(1.0, 0.0)),
        ]);
        let root = SearchRoot::resolve(Path::new(".")).unwrap();
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let ranking =
            Ranker::new(&query, top(1), threshold(0.9)).rank(&root, &images, &[3], &mut timing);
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
        let query = [embedding(1.0, 0.0)];
        let images = IndexSnapshot::from_test_images(vec![(
            PathBuf::from("boundary.jpg"),
            embedding(0.5, 3.0_f32.sqrt() / 2.0),
        )]);
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        let root = SearchRoot::resolve(Path::new(".")).unwrap();

        let accepted =
            Ranker::new(&query, top(1), threshold(0.5)).rank(&root, &images, &[], &mut timing);
        let rejected = Ranker::new(&query, top(1), threshold(0.500_001)).rank(
            &root,
            &images,
            &[],
            &mut timing,
        );

        assert_eq!(accepted.matches().len(), 1);
        assert!(matches!(rejected, Ranking::NoMatch { closest: Some(_) }));
    }

    fn combined(candidates: &[(&str, f32, f32)], thresholds: Thresholds, limit: usize) -> Ranking {
        let images = IndexSnapshot::from_test_images(
            candidates
                .iter()
                .map(|&(name, image, text)| {
                    let mut values = vec![0.0; EMBEDDING_DIM];
                    values[0] = image;
                    values[1] = text;
                    values[2] = (1.0 - image * image - text * text).sqrt();
                    (
                        name.into(),
                        NormalizedEmbedding::from_model_output(values).unwrap(),
                    )
                })
                .collect(),
        );
        let root = SearchRoot::resolve(Path::new(".")).unwrap();
        let mut timing = TimingRecorder::new(true, crate::model::timing_metadata());
        let image = embedding(1.0, 0.0);
        let ranking = Ranker::new(&[image], top(limit), thresholds.image).rank_with_text(
            &embedding(0.0, 1.0),
            thresholds.text,
            &root,
            &images,
            images.find(Path::new("query.jpg")).as_slice(),
            &mut timing,
        );
        assert_eq!(timing.phase_invocations(Phase::SimilarityScoring), 1);
        ranking
    }

    #[test]
    fn combined_filters_each_cosine_and_ranks_against_all_non_query_rows() {
        let candidates = [
            ("a.jpg", 0.90, 0.26),
            ("b.jpg", 0.65, 0.40),
            ("c.jpg", 0.45, 0.27),
            ("d.jpg", 0.30, 0.25),
            ("e.jpg", 0.70, 0.24),
            ("query.jpg", 1.0, 0.0),
        ];
        let ranking = combined(&candidates, Thresholds::default(), 5);
        let results = ranking.matches();
        assert_eq!(results.len(), 2);
        // The raw sum favors a.jpg. The text MAD is only 0.01, so b.jpg wins.
        assert_eq!(results[0].path, Path::new("./b.jpg"));
        assert_eq!(results[1].path, Path::new("./a.jpg"));
        assert!((results[0].score - 14.0 / 1.4826).abs() < 0.0001);
        assert!((results[1].score - 1.25 / 1.4826).abs() < 0.0001);
        let terms = results[0].terms.unwrap();
        assert!((terms.image_score - 0.65).abs() < 1e-6);
        assert!((terms.text_score.unwrap() - 0.40).abs() < 1e-6);

        let strict = Thresholds {
            image: threshold(1.0),
            text: threshold(1.0),
        };
        let Ranking::NoMatch {
            closest: Some(closest),
        } = combined(&candidates, strict, 1)
        else {
            panic!("expected a closest candidate");
        };
        assert_eq!(closest.path, results[0].path);
        assert_eq!(closest.score, results[0].score);
    }

    #[test]
    fn combined_zero_mad_ignores_outliers_and_breaks_ties_by_path() {
        let all = Thresholds {
            image: threshold(-1.0),
            text: threshold(-1.0),
        };
        let ranking = combined(
            &[
                ("a.jpg", 0.65, 0.3),
                ("a/x.jpg", 0.65, 0.3),
                ("outlier.jpg", 0.8, 0.5),
                ("query.jpg", 1.0, 0.0),
            ],
            all,
            1,
        );
        let results = ranking.matches();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].path, Path::new("./a/x.jpg"));
        assert_eq!(results[0].score, 0.0);
    }

    #[test]
    fn combined_empty_and_query_only_have_no_closest() {
        for candidates in [&[][..], &[("query.jpg", 1.0, 0.0)]] {
            assert!(matches!(
                combined(candidates, Thresholds::default(), 1),
                Ranking::NoMatch { closest: None }
            ));
        }
    }

    #[test]
    fn even_sample_averages_middle_values_for_center_and_mad() {
        let scale = RobustScale::new(vec![0.8, 0.1, 0.4, 0.2]);
        assert!((scale.median - 0.3).abs() < 1e-6);
        assert!((scale.scale - 0.15 * 1.4826).abs() < 1e-6);
    }

    #[test]
    fn only_combined_json_has_raw_term_scores() {
        let mut result = SearchResult {
            path: "a.jpg".into(),
            score: 0.5,
            terms: None,
        };
        assert_eq!(
            serde_json::to_value(&result).unwrap(),
            serde_json::json!({"path":"a.jpg", "score":0.5})
        );
        result.terms = Some(TermScores {
            image_score: 0.75,
            text_score: Some(0.25),
        });
        assert_eq!(
            serde_json::to_value(result).unwrap(),
            serde_json::json!({"path":"a.jpg", "score":0.5, "image_score":0.75, "text_score":0.25})
        );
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
                    terms: None,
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
        let query = [embedding(1.0, 0.0)];
        let root = SearchRoot::resolve(Path::new(".")).unwrap();
        let mut timing = TimingRecorder::disabled(crate::model::timing_metadata());
        for corpus_size in [10_000, 100_000] {
            let images = synthetic_images(corpus_size);
            for threshold in [Thresholds::default().text.get(), -1.0] {
                for top in [5, 10, 100] {
                    let expected = rank_full_sort(&root, &query[0], &images, top, threshold);
                    let ranker = Ranker::new(
                        &query,
                        NonZeroUsize::new(top).unwrap(),
                        SimilarityThreshold::try_from(threshold).unwrap(),
                    );
                    let ranking = ranker.rank(&root, &images, &[], &mut timing);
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
                            &root, &query[0], &images, top, threshold,
                        ));
                        full_sort.push(started.elapsed());

                        let started = Instant::now();
                        std::hint::black_box(ranker.rank(&root, &images, &[], &mut timing));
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
