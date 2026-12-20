from rest_framework.pagination import CursorPagination, PageNumberPagination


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


class PersonCursorPagination(PageNumberPagination):
    """Paginated listing for detected person clusters (avoids CursorPagination offset_cutoff=1000)."""

    page_size = 60
    page_size_query_param = "page_size"
    max_page_size = 200
