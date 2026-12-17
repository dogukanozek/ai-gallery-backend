import json

from django.core.management.base import BaseCommand

from apps.gallery.services.library_scanner import discover_photo_roots, scan_local_library
from apps.gallery.tasks import scan_local_library_task


class Command(BaseCommand):
    help = "Discover and scan local OS photo directories into the gallery."

    def add_arguments(self, parser):
        parser.add_argument(
            "--enqueue",
            action="store_true",
            help="Queue the scan on Celery (ingest_fast) instead of running synchronously.",
        )
        parser.add_argument(
            "--no-prune",
            action="store_true",
            help="Do not remove database records for missing local-scan files.",
        )

    def handle(self, *args, **options):
        if options["enqueue"]:
            roots = discover_photo_roots()
            task = scan_local_library_task.delay(force=True)
            self.stdout.write(
                json.dumps(
                    {
                        "status": "queued",
                        "task_id": str(task.id),
                        "discovered_roots": [str(r.path) for r in roots],
                    }
                )
            )
            return

        result = scan_local_library(
            prune_missing=False if options["no_prune"] else None
        )
        self.stdout.write(json.dumps(result))
