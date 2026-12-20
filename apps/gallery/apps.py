from django.apps import AppConfig


class GalleryConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "apps.gallery"
    verbose_name = "Gallery"

    def ready(self) -> None:
        from celery.signals import worker_process_shutdown

        def _shutdown_exiftool(**kwargs) -> None:
            from apps.gallery.services.exif import close_persistent_exiftool

            close_persistent_exiftool()

        worker_process_shutdown.connect(
            _shutdown_exiftool,
            dispatch_uid="gallery.close_persistent_exiftool",
            weak=False,
        )
