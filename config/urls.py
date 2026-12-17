from django.contrib import admin
from django.http import JsonResponse
from django.urls import include, path


def root_status(request):
    return JsonResponse(
        {
            "service": "ai-gallery-backend",
            "status": "running",
            "health": "/api/health/",
        }
    )


urlpatterns = [
    path("", root_status, name="root-status"),
    path("admin/", admin.site.urls),
    path("api/", include("apps.gallery.urls")),
]
