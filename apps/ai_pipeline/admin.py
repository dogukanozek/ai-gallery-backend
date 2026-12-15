from django.contrib import admin

from apps.ai_pipeline.models import Face, PersonCluster


@admin.register(PersonCluster)
class PersonClusterAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "created_at")
    search_fields = ("name",)
    readonly_fields = ("id", "created_at")


@admin.register(Face)
class FaceAdmin(admin.ModelAdmin):
    list_display = ("id", "photo", "cluster", "confidence", "created_at")
    list_filter = ("cluster",)
    readonly_fields = ("id", "created_at")
