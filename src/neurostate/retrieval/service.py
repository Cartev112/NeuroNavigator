"""Strictly filtered two-stage retrieval service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import faiss
import joblib
import numpy as np
import zarr
from sklearn.preprocessing import normalize

from neurostate.data.manifests import read_manifest
from neurostate.embeddings.pooling import resample_sequence, temporal_pyramid_pool
from neurostate.retrieval.soft_dtw import soft_dtw
from neurostate.schemas import EpisodeRecord, RecordingRecord


@dataclass(frozen=True)
class RetrievalFilters:
    exclude_same_episode: bool = True
    exclude_same_recording: bool = False
    exclude_same_subject: bool = True
    cross_dataset_only: bool = False
    minimum_quality_score: float = 0.0
    minimum_duration_ratio: float = 0.25
    maximum_duration_ratio: float = 4.0
    cluster_id: int | None = None
    time_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class RetrievalResult:
    episode_id: str
    similarity: float
    vector_similarity: float
    soft_dtw_distance: float
    dataset: str
    subject_id: str
    recording_id: str
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    cluster_id: int | None
    quality_score: float


DEFAULT_RETRIEVAL_FILTERS = RetrievalFilters()


class RetrievalService:
    def __init__(
        self,
        episodes_root: Path,
        recordings_path: Path,
        index_root: Path,
        trajectory_root: Path | None = None,
    ) -> None:
        self.episodes = read_manifest(episodes_root / "episodes.parquet", EpisodeRecord)
        cluster_labels_path = (
            index_root.parent.parent / "clustering" / index_root.name / "labels.npy"
        )
        if cluster_labels_path.exists():
            cluster_labels = np.load(cluster_labels_path)
            if len(cluster_labels) != len(self.episodes):
                raise ValueError("cluster label count does not match episode index")
            self.episodes = [
                item.model_copy(update={"cluster_id": int(cluster_labels[index])})
                for index, item in enumerate(self.episodes)
            ]
        recordings = read_manifest(recordings_path, RecordingRecord)
        self.recordings = {item.recording_id: item for item in recordings}
        self.by_id = {item.episode_id: item for item in self.episodes}
        self.index = faiss.read_index(str(index_root / "episodes.faiss"))
        self.vectors = np.load(index_root / "vectors_128.npy", mmap_mode="r")
        self.sequences = zarr.open_group(str(episodes_root / "sequences.zarr"), mode="r")
        self.scaler = joblib.load(index_root / "pyramid_scaler.joblib")
        self.pca = joblib.load(index_root / "pyramid_pca.joblib")
        self.trajectory_root = trajectory_root

    def _sequence(self, episode: EpisodeRecord) -> np.ndarray:
        index = episode.vector_store_index
        if index is None:
            raise ValueError(f"episode {episode.episode_id} has no sequence index")
        offsets = self.sequences["offsets"]
        return np.asarray(self.sequences["values"][offsets[index] : offsets[index + 1]])

    def _allowed(
        self, query: EpisodeRecord, candidate: EpisodeRecord, filters: RetrievalFilters
    ) -> bool:
        if filters.exclude_same_episode and candidate.episode_id == query.episode_id:
            return False
        if filters.exclude_same_recording and candidate.recording_id == query.recording_id:
            return False
        if filters.exclude_same_subject and candidate.subject_id == query.subject_id:
            return False
        query_dataset = self.recordings[query.recording_id].dataset
        candidate_dataset = self.recordings[candidate.recording_id].dataset
        if filters.cross_dataset_only and candidate_dataset == query_dataset:
            return False
        if candidate.quality_score < filters.minimum_quality_score:
            return False
        duration_ratio = candidate.duration_seconds / query.duration_seconds
        if not filters.minimum_duration_ratio <= duration_ratio <= filters.maximum_duration_ratio:
            return False
        if filters.cluster_id is not None and candidate.cluster_id != filters.cluster_id:
            return False
        if filters.time_range is not None:
            start, end = filters.time_range
            if candidate.start_seconds < start or candidate.end_seconds > end:
                return False
        return True

    def query_episode(
        self,
        episode_id: str,
        *,
        k: int = 20,
        candidate_count: int = 100,
        alpha: float = 0.5,
        gamma: float = 1.0,
        rerank: bool = True,
        filters: RetrievalFilters = DEFAULT_RETRIEVAL_FILTERS,
    ) -> list[RetrievalResult]:
        query = self.by_id[episode_id]
        store_index = query.vector_store_index
        if store_index is None:
            raise ValueError(f"episode {episode_id} has no vector index")
        return self._query(
            query,
            np.asarray(self.vectors[store_index]),
            self._sequence(query),
            k=k,
            candidate_count=candidate_count,
            alpha=alpha,
            gamma=gamma,
            rerank=rerank,
            filters=filters,
        )

    def query_range(
        self,
        recording_id: str,
        start_seconds: float,
        end_seconds: float,
        *,
        k: int = 20,
        candidate_count: int = 100,
        alpha: float = 0.5,
        gamma: float = 1.0,
        rerank: bool = True,
        filters: RetrievalFilters = DEFAULT_RETRIEVAL_FILTERS,
    ) -> list[RetrievalResult]:
        """Query an arbitrary recording interval using the fitted index transforms."""
        if self.trajectory_root is None:
            raise ValueError("trajectory_root is required for range queries")
        recording = self.recordings.get(recording_id)
        if recording is None:
            raise KeyError(f"unknown recording: {recording_id}")
        if start_seconds < 0 or end_seconds <= start_seconds:
            raise ValueError("range end must be greater than its non-negative start")
        path = self.trajectory_root / recording_id / "trajectory.zarr"
        if not path.exists():
            raise FileNotFoundError(f"trajectory is unavailable: {path}")
        group = zarr.open_group(str(path), mode="r")
        timestamps = np.asarray(group["patch_timestamps"])
        start = int(np.searchsorted(timestamps, start_seconds, side="left"))
        end = int(np.searchsorted(timestamps, end_seconds, side="right"))
        if end <= start:
            raise ValueError("range contains no trajectory patches")
        raw = np.asarray(group["latent_final"][start:end], dtype=np.float32)
        reduced = np.asarray(group["latent_pca"][start:end, :32], dtype=np.float32)
        quality = np.asarray(group["quality_scores"][start:end], dtype=np.float32)
        pyramid = temporal_pyramid_pool(raw)[None, :]
        vector = normalize(self.pca.transform(self.scaler.transform(pyramid)))[0].astype(
            np.float32
        )
        query = EpisodeRecord(
            episode_id=f"range:{recording_id}:{start_seconds:.6f}-{end_seconds:.6f}",
            recording_id=recording_id,
            subject_id=recording.subject_id,
            start_patch=start,
            end_patch=end,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            duration_seconds=end_seconds - start_seconds,
            cluster_id=None,
            quality_score=float(quality.mean()),
            vector_store_index=None,
            dominant_evaluation_label=None,
            label_overlap_fraction=None,
            previous_episode_id=None,
            next_episode_id=None,
        )
        return self._query(
            query,
            vector,
            resample_sequence(reduced, 128),
            k=k,
            candidate_count=candidate_count,
            alpha=alpha,
            gamma=gamma,
            rerank=rerank,
            filters=filters,
        )

    def _query(
        self,
        query: EpisodeRecord,
        query_vector: np.ndarray,
        query_sequence: np.ndarray,
        *,
        k: int,
        candidate_count: int,
        alpha: float,
        gamma: float,
        rerank: bool,
        filters: RetrievalFilters,
    ) -> list[RetrievalResult]:
        search_count = min(self.index.ntotal, max(candidate_count, k) * 4)
        similarities, indices = self.index.search(
            np.asarray(query_vector, dtype=np.float32)[None, :], search_count
        )
        candidates = [
            (self.episodes[int(index)], float(similarity))
            for index, similarity in zip(indices[0], similarities[0], strict=True)
            if index >= 0 and self._allowed(query, self.episodes[int(index)], filters)
        ][:candidate_count]
        if not candidates:
            return []
        distances = np.zeros(len(candidates), dtype=np.float64)
        if rerank:
            distances = np.asarray(
                [soft_dtw(query_sequence, self._sequence(item), gamma) for item, _ in candidates]
            )
            distance_range = float(distances.max() - distances.min())
            normalized = (
                (distances - distances.min()) / distance_range
                if distance_range > 0
                else np.zeros_like(distances)
            )
        else:
            normalized = np.zeros_like(distances)
            alpha = 1.0
        ranked = sorted(
            (
                (
                    alpha * (1.0 - vector_similarity) + (1.0 - alpha) * normalized[index],
                    item,
                    vector_similarity,
                    float(distances[index]),
                )
                for index, (item, vector_similarity) in enumerate(candidates)
            ),
            key=lambda row: row[0],
        )[:k]
        return [
            RetrievalResult(
                episode_id=item.episode_id,
                similarity=1.0 - combined_distance,
                vector_similarity=vector_similarity,
                soft_dtw_distance=sequence_distance,
                dataset=self.recordings[item.recording_id].dataset,
                subject_id=item.subject_id,
                recording_id=item.recording_id,
                start_seconds=item.start_seconds,
                end_seconds=item.end_seconds,
                duration_seconds=item.duration_seconds,
                cluster_id=item.cluster_id,
                quality_score=item.quality_score,
            )
            for combined_distance, item, vector_similarity, sequence_distance in ranked
        ]
