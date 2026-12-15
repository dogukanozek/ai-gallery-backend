from django.urls import path

from apps.gallery.views import CheckHashesView, HealthCheckView, PhotoUploadView

app_name = "gallery"

urlpatterns = [
    path("health/", HealthCheckView.as_view(), name="health"),
    path("gallery/check-hashes/", CheckHashesView.as_view(), name="check-hashes"),
    path("gallery/upload/", PhotoUploadView.as_view(), name="upload"),
]
