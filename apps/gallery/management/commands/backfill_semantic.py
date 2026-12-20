import json

from django.conf import settings
from django.core.management.base import BaseCommand

from apps.ai_pipeline.tasks import backfill_semantic_for_photo
from apps.gallery.models import Photo


class Command(BaseCommand):
    help = "Generate missing semantic_embedding vectors for existing photos."

    def add_arguments(self, parser):
        parser.add_argument(
            "--enqueue",
            action="store_true",
            help="Queue backfill tasks on Celery (ai_inference) instead of running synchronously.",
        )
        parser.add_argument(
            "--include-failed",
            action="store_true",
            help="Also include photos whose ai_status is FAILED.",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=0,
            help="Maximum number of photos to process (0 = no limit).",
        )

    def handle(self, *args, **options):
        if not getattr(settings, "AI_ENABLE_SEMANTIC", True):
            self.stderr.write(
                self.style.WARNING(
                    "AI_ENABLE_SEMANTIC is False. Set AI_ENABLE_SEMANTIC=True in .env to run semantic backfill."
                )
            )
            self.stdout.write(json.dumps({"status": "disabled", "queued": 0, "completed": 0}))
            return

        qs = Photo.objects.filter(
            media_status=Photo.MediaStatus.COMPLETED,
            semantic_embedding__isnull=True,
        ).order_by("-created_at")
        if not options["include_failed"]:
            qs = qs.exclude(ai_status=Photo.AIStatus.FAILED)

        limit = int(options["limit"] or 0)
        if limit > 0:
            qs = qs[:limit]

        photo_ids = [str(pid) for pid in qs.values_list("id", flat=True)]
        if not photo_ids:
            self.stdout.write(json.dumps({"status": "ok", "total": 0, "queued": 0, "completed": 0}))
            return

        if options["enqueue"]:
            for pid in photo_ids:
                backfill_semantic_for_photo.delay(pid)
            self.stdout.write(
                json.dumps({"status": "queued", "total": len(photo_ids), "queued": len(photo_ids)})
            )
            return

        completed = 0
        failed = 0
        for pid in photo_ids:
            result = backfill_semantic_for_photo(pid)
            if result.get("status") == "completed":
                completed += 1
            elif result.get("status") in ("failed", "empty_vector", "file_missing"):
                failed += 1

        self.stdout.write(
            json.dumps(
                {
                    "status": "completed",
                    "total": len(photo_ids),
                    "completed": completed,
                    "failed": failed,
                }
            )
        )
