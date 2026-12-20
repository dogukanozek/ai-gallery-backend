from django.contrib import admin

from apps.ai_pipeline.models import Face, PersonCluster, PhotoVLMCache


@admin.register(PersonCluster)
class PersonClusterAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "centroid_count", "created_at")
    search_fields = ("name",)
    readonly_fields = ("id", "created_at")


@admin.register(Face)
class FaceAdmin(admin.ModelAdmin):
    list_display = ("id", "photo", "cluster", "confidence", "created_at")
    list_filter = ("cluster",)
    readonly_fields = ("id", "created_at")


@admin.register(PhotoVLMCache)
class PhotoVLMCacheAdmin(admin.ModelAdmin):
    list_display = ("photo", "model_name", "model_version", "processed_at")
    search_fields = ("caption", "model_name", "model_version")
    readonly_fields = ("processed_at",)
