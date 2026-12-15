from django.urls import path

from apps.gallery.views import HealthCheckView

app_name = "gallery"

urlpatterns = [
    path("health/", HealthCheckView.as_view(), name="health"),
]
