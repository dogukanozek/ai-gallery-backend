from django.contrib import admin

from apps.gallery.models import Album, Photo


@admin.register(Photo)
class PhotoAdmin(admin.ModelAdmin):
    list_display = (
        "original_filename",
        "source_type",
        "sha256",
        "media_status",
        "ai_status",
        "taken_at",
        "created_at",
    )
    list_filter = ("source_type", "media_status", "ai_status", "is_favorite", "has_text")
    search_fields = ("original_filename", "relative_source_path", "sha256")
    readonly_fields = ("id", "sha256", "created_at")


@admin.register(Album)
class AlbumAdmin(admin.ModelAdmin):
    list_display = ("title", "created_at")
    search_fields = ("title",)
    readonly_fields = ("id", "created_at")
