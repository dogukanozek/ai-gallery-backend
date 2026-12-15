from celery import shared_task


@shared_task(name="ai_pipeline.ping")
def ping_worker() -> str:
    """Simple task to verify Celery worker responsiveness."""
    return "pong"
