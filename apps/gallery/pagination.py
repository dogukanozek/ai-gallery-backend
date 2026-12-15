from rest_framework.pagination import CursorPagination


class PhotoCursorPagination(CursorPagination):
    """Cursor-based pagination for gallery photo streams."""

    page_size = 60
    page_size_query_param = "page_size"
    max_page_size = 200
    ordering = ("-effective_date", "-id")

    def get_ordering(self, request, queryset, view):
        if getattr(view, "_has_semantic_vector", False):
            return ("semantic_distance", "id")
        sort = request.query_params.get("sort", "newest")
        if sort == "oldest":
            return ("effective_date", "id")
        return ("-effective_date", "-id")


class AlbumCursorPagination(CursorPagination):
    """Cursor-based pagination for album listings."""

    page_size = 40
    page_size_query_param = "page_size"
    max_page_size = 100
    ordering = ("-created_at", "-id")


class PersonCursorPagination(CursorPagination):
    """Cursor-based pagination for detected person clusters, most frequent first."""

    page_size = 60
    page_size_query_param = "page_size"
    max_page_size = 200
    ordering = ("-photo_count", "-created_at", "-id")
