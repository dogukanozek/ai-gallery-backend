from django.conf import settings
from django.db import transaction
from django.db.models import Q
from pgvector.django import CosineDistance

from apps.ai_pipeline.models import Face, PersonCluster


def assign_unclustered_faces(distance_threshold: float | None = None) -> dict[str, int]:
    """
    Assign unclustered Face records to the nearest existing PersonCluster
    using pgvector cosine distance, or create a new PersonCluster when none match.
    """
    threshold = (
        distance_threshold
        if distance_threshold is not None
        else float(getattr(settings, "FACE_CLUSTER_DISTANCE_THRESHOLD", 0.45))
    )

    unclustered = list(
        Face.objects.filter(cluster__isnull=True, embedding__isnull=False).order_by(
            "-confidence", "created_at"
        )
    )
    if not unclustered:
        return {"total_processed": 0, "assigned_existing": 0, "created_clusters": 0}

    assigned_existing = 0
    created_clusters = 0

    for face in unclustered:
        nearest = (
            Face.objects.filter(cluster__isnull=False, embedding__isnull=False)
            .annotate(distance=CosineDistance("embedding", face.embedding))
            .order_by("distance")
            .first()
        )

        if nearest is not None and nearest.distance <= threshold:
            cluster = nearest.cluster
            face.cluster = cluster
            face.save(update_fields=["cluster"])
            if cluster.cover_face_id is None:
                cluster.cover_face = face
                cluster.save(update_fields=["cover_face"])
            assigned_existing += 1
        else:
            with transaction.atomic():
                cluster = PersonCluster.objects.create(cover_face=face)
                face.cluster = cluster
                face.save(update_fields=["cluster"])
            created_clusters += 1

    return {
        "total_processed": len(unclustered),
        "assigned_existing": assigned_existing,
        "created_clusters": created_clusters,
    }


def merge_person_clusters(
    target_cluster_id: str,
    source_cluster_ids: list[str],
) -> PersonCluster:
    """Merge one or more source PersonClusters into target_cluster_id."""
    with transaction.atomic():
        target = PersonCluster.objects.select_for_update().get(id=target_cluster_id)
        sources = list(
            PersonCluster.objects.select_for_update()
            .filter(id__in=source_cluster_ids)
            .exclude(id=target.id)
        )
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

    summary = assign_unclustered_faces(distance_threshold=threshold)
    summary["threshold"] = threshold
    return summary
