from django.apps import AppConfig


class AiPipelineConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "apps.ai_pipeline"
    verbose_name = "AI Pipeline"

    def ready(self) -> None:
        import apps.ai_pipeline.signals  # noqa: F401
