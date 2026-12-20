import logging
from typing import Any

import numpy as np
from django.conf import settings
from django.db import transaction
from django.db.models import Q

from apps.ai_pipeline.models import Face, PersonCluster

logger = logging.getLogger(__name__)


def _normalize_vec(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    vec = np.asarray(raw, dtype=np.float32)
    if vec.ndim != 1 or vec.size != 512:
        return None
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0.0:
        return None
    return vec / norm


def recompute_cluster_centroid(cluster: PersonCluster) -> None:
    """Recompute normalized centroid and centroid_count from member Face embeddings."""
    embeddings = list(
        Face.objects.filter(cluster=cluster, embedding__isnull=False).values_list(
            "embedding", flat=True
        )
    )
    valid = [v for e in embeddings if (v := _normalize_vec(e)) is not None]
    if not valid:
        cluster.centroid = None
        cluster.centroid_count = 0
    else:
        mean_vec = np.mean(np.stack(valid, axis=0), axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if np.isfinite(norm) and norm > 0.0:
            cluster.centroid = (mean_vec / norm).tolist()
            cluster.centroid_count = len(valid)
        else:
            cluster.centroid = None
            cluster.centroid_count = 0
    cluster.save(update_fields=["centroid", "centroid_count"])


def assign_unclustered_faces(distance_threshold: float | None = None) -> dict[str, int]:
    """
    Assign unclustered Face records to the nearest existing PersonCluster using
    normalized cluster centroids (batch NumPy cosine distance) to prevent HNSW
    post-filtering misses, single-linkage chaining, and N+1 SQL queries.
    Prevents two faces from the same photo from sharing a cluster.
    """
    threshold = (
        distance_threshold
        if distance_threshold is not None
        else float(getattr(settings, "FACE_CLUSTER_DISTANCE_THRESHOLD", 0.58))
    )

    unclustered = list(
        Face.objects.filter(cluster__isnull=True, embedding__isnull=False).order_by(
            "-confidence", "created_at"
        )
    )
    if not unclustered:
        return {"total_processed": 0, "assigned_existing": 0, "created_clusters": 0}

    existing_clusters = list(PersonCluster.objects.all())
    # Backfill centroids for any legacy clusters missing centroid data
    cluster_ids_needing_centroid = [
        c.id for c in existing_clusters if c.centroid is None or c.centroid_count == 0
    ]
    if cluster_ids_needing_centroid:
        faces_by_cluster: dict[Any, list[np.ndarray]] = {}
        for cid, emb in Face.objects.filter(
            cluster_id__in=cluster_ids_needing_centroid, embedding__isnull=False
        ).values_list("cluster_id", "embedding"):
            normed = _normalize_vec(emb)
            if normed is not None:
                faces_by_cluster.setdefault(cid, []).append(normed)
        to_update_centroids = []
        for cluster in existing_clusters:
            if cluster.id in faces_by_cluster:
                vecs = faces_by_cluster[cluster.id]
                mean_vec = np.mean(np.stack(vecs, axis=0), axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if np.isfinite(norm) and norm > 0.0:
                    cluster.centroid = (mean_vec / norm).tolist()
                    cluster.centroid_count = len(vecs)
                    to_update_centroids.append(cluster)
        if to_update_centroids:
            PersonCluster.objects.bulk_update(
                to_update_centroids, ["centroid", "centroid_count"], batch_size=200
            )

    # Build in-memory cluster state
    cluster_objs: list[PersonCluster] = []
    centroid_vecs: list[np.ndarray] = []
    centroid_counts: list[int] = []
    cluster_photo_ids: list[set[Any]] = []
    id_to_idx: dict[Any, int] = {}

    for c in existing_clusters:
        vec = _normalize_vec(c.centroid)
        if vec is not None:
            idx = len(cluster_objs)
            cluster_objs.append(c)
            centroid_vecs.append(vec)
            centroid_counts.append(max(1, int(c.centroid_count or 1)))
            cluster_photo_ids.append(set())
            id_to_idx[c.id] = idx

    if id_to_idx:
        for cid, pid in Face.objects.filter(cluster_id__in=id_to_idx.keys()).values_list(
            "cluster_id", "photo_id"
        ):
            idx = id_to_idx.get(cid)
            if idx is not None:
                cluster_photo_ids[idx].add(pid)

    assigned_existing = 0
    created_clusters = 0
    dirty_cluster_indices: set[int] = set()
    faces_to_update: list[Face] = []
    new_clusters: list[tuple[PersonCluster, Face]] = []

    for face in unclustered:
        vec = _normalize_vec(face.embedding)
        if vec is None:
            continue

        best_idx = -1
        best_dist = float("inf")
        if centroid_vecs:
            mat = np.stack(centroid_vecs, axis=0)
            dists = 1.0 - (mat @ vec)
            # Exclude clusters already present on this photo
            for idx, photo_set in enumerate(cluster_photo_ids):
                if face.photo_id in photo_set:
                    dists[idx] = float("inf")
            cand_idx = int(np.argmin(dists))
            cand_dist = float(dists[cand_idx])
            if np.isfinite(cand_dist) and cand_dist <= threshold:
                best_idx = cand_idx
                best_dist = cand_dist

        if best_idx >= 0:
            cluster = cluster_objs[best_idx]
            face.cluster = cluster
            faces_to_update.append(face)
            if cluster.cover_face_id is None:
                cluster.cover_face = face
            # Update running normalized centroid
            count = centroid_counts[best_idx]
            updated = (centroid_vecs[best_idx] * count) + vec
            norm = float(np.linalg.norm(updated))
            if np.isfinite(norm) and norm > 0.0:
                centroid_vecs[best_idx] = updated / norm
                centroid_counts[best_idx] = count + 1
            cluster_photo_ids[best_idx].add(face.photo_id)
            dirty_cluster_indices.add(best_idx)
            assigned_existing += 1
        else:
            cluster = PersonCluster(
                cover_face=face,
                centroid=vec.tolist(),
                centroid_count=1,
            )
            new_clusters.append((cluster, face))
            idx = len(cluster_objs)
            cluster_objs.append(cluster)
            centroid_vecs.append(vec)
            centroid_counts.append(1)
            cluster_photo_ids.append({face.photo_id})
            created_clusters += 1

    with transaction.atomic():
        if new_clusters:
            PersonCluster.objects.bulk_create([c for c, _ in new_clusters], batch_size=200)
            for cluster, face in new_clusters:
                face.cluster = cluster
                faces_to_update.append(face)

        # Persist updated centroids and cover faces for existing/dirty clusters
        dirty_objs = []
        for idx in dirty_cluster_indices:
            c = cluster_objs[idx]
            c.centroid = centroid_vecs[idx].tolist()
            c.centroid_count = centroid_counts[idx]
            dirty_objs.append(c)
        if dirty_objs:
            PersonCluster.objects.bulk_update(
                dirty_objs, ["centroid", "centroid_count", "cover_face"], batch_size=200
            )

        # Also persist final centroids for newly created clusters that gained extra faces
        created_set = {id(c) for c, _ in new_clusters}
        new_extra_objs = [
            cluster_objs[idx]
            for idx in dirty_cluster_indices
            if id(cluster_objs[idx]) in created_set
        ]
        if new_extra_objs:
            PersonCluster.objects.bulk_update(
                new_extra_objs, ["centroid", "centroid_count"], batch_size=200
            )

        if faces_to_update:
            Face.objects.bulk_update(faces_to_update, ["cluster"], batch_size=500)

    return {
        "total_processed": len(unclustered),
        "assigned_existing": assigned_existing,
        "created_clusters": created_clusters,
    }


def merge_person_clusters(
    target_cluster_id: str,
    source_cluster_ids: list[str],
) -> PersonCluster:
    """Merge one or more source PersonClusters into target_cluster_id with deadlock-safe locking."""
    all_ids = sorted({str(target_cluster_id), *(str(sid) for sid in source_cluster_ids)})
    with transaction.atomic():
        locked_clusters = list(
            PersonCluster.objects.select_for_update()
            .filter(id__in=all_ids)
            .order_by("id")
        )
        locked_by_id = {str(c.id): c for c in locked_clusters}
        target = locked_by_id.get(str(target_cluster_id))
        if target is None:
            raise PersonCluster.DoesNotExist(
                f"Target PersonCluster {target_cluster_id} does not exist."
            )

        sources = [c for cid, c in locked_by_id.items() if cid != str(target.id)]
        if not sources:
            return target

        source_ids = [s.id for s in sources]
        Face.objects.filter(cluster_id__in=source_ids).update(cluster=target)

        if not target.name:
            for src in sources:
                if src.name:
                    target.name = src.name
                    break

        if target.cover_face_id is None:
            first_face = Face.objects.filter(cluster=target).first()
            if first_face:
                target.cover_face = first_face

        target.save(update_fields=["name", "cover_face"])
        PersonCluster.objects.filter(id__in=source_ids).delete()
        recompute_cluster_centroid(target)

    return target


def recluster_all_faces(
    distance_threshold: float | None = None,
    reset_all: bool = False,
) -> dict[str, int | float]:
    """
    Re-cluster faces using the configured cosine distance threshold.
    By default, named PersonClusters are preserved so unnamed faces can merge
    into them without losing user labels.
    """
    threshold = (
        distance_threshold
        if distance_threshold is not None
        else float(getattr(settings, "FACE_CLUSTER_DISTANCE_THRESHOLD", 0.58))
    )

    with transaction.atomic():
        if reset_all:
            Face.objects.update(cluster=None)
            PersonCluster.objects.all().delete()
        else:
            named_filter = Q(name__isnull=False) & ~Q(name="")
            unnamed_clusters = PersonCluster.objects.exclude(named_filter)
            Face.objects.filter(cluster__in=unnamed_clusters).update(cluster=None)
            unnamed_clusters.delete()
            for cluster in PersonCluster.objects.filter(named_filter):
                recompute_cluster_centroid(cluster)

    summary = assign_unclustered_faces(distance_threshold=threshold)
    summary["threshold"] = threshold
    return summary
