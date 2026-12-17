from django.urls import path

from apps.gallery.views import (
    AlbumDetailView,
    AlbumListCreateView,
    AlbumPhotosView,
    CheckHashesView,
    FaceCropView,
    GalleryAIStatusView,
    GalleryFilterOptionsView,
    HealthCheckView,
    LibraryScanStatusView,
    LibraryScanTriggerView,
    PersonClusterBulkDeleteView,
    PersonClusterDetailView,
    PersonClusterListView,
    PersonClusterMergeView,
    PersonClusterReclusterView,
    PhotoBulkDeleteView,
    PhotoBulkFavoriteView,
    PhotoDetailView,
    PhotoListView,
    PhotoOriginalView,
    PhotoReprocessView,
    PhotoSemanticSearchView,
    PhotoThumbnailView,
    PhotoUploadView,
    SimilarFramesView,
)

app_name = "gallery"

urlpatterns = [
    path("health/", HealthCheckView.as_view(), name="health"),
    path("gallery/check-hashes/", CheckHashesView.as_view(), name="check-hashes"),
    path("gallery/upload/", PhotoUploadView.as_view(), name="upload"),
    path("gallery/photos/", PhotoListView.as_view(), name="photo-list"),
    path(
        "gallery/photos/semantic-search/",
        PhotoSemanticSearchView.as_view(),
        name="photo-semantic-search",
    ),
    path(
        "gallery/photos/similar/",
        SimilarFramesView.as_view(),
        name="photo-similar",
    ),
    path(
        "gallery/photos/bulk-favorite/",
        PhotoBulkFavoriteView.as_view(),
        name="photo-bulk-favorite",
    ),
    path(
        "gallery/photos/bulk-delete/",
        PhotoBulkDeleteView.as_view(),
        name="photo-bulk-delete",
    ),
    path(
        "gallery/photos/reprocess/",
        PhotoReprocessView.as_view(),
        name="photo-reprocess",
    ),
    path(
        "gallery/ai-status/",
        GalleryAIStatusView.as_view(),
        name="gallery-ai-status",
    ),
    path(
        "gallery/filter-options/",
        GalleryFilterOptionsView.as_view(),
        name="gallery-filter-options",
    ),
    path(
        "gallery/library/status/",
        LibraryScanStatusView.as_view(),
        name="library-scan-status",
    ),
    path(
        "gallery/library/scan/",
        LibraryScanTriggerView.as_view(),
        name="library-scan-trigger",
    ),
    path(
        "gallery/photos/<uuid:photo_id>/",
        PhotoDetailView.as_view(),
        name="photo-detail",
    ),
    path(
        "gallery/photos/<uuid:photo_id>/thumb/<int:size>/",
        PhotoThumbnailView.as_view(),
        name="photo-thumb",
    ),
    path(
        "gallery/photos/<uuid:photo_id>/original/",
        PhotoOriginalView.as_view(),
        name="photo-original",
    ),
    path("gallery/albums/", AlbumListCreateView.as_view(), name="album-list-create"),
    path(
        "gallery/albums/<uuid:album_id>/",
        AlbumDetailView.as_view(),
        name="album-detail",
    ),
    path(
        "gallery/albums/<uuid:album_id>/photos/",
        AlbumPhotosView.as_view(),
        name="album-photos",
    ),
    path("gallery/people/", PersonClusterListView.as_view(), name="person-list"),
    path(
        "gallery/people/merge/",
        PersonClusterMergeView.as_view(),
        name="person-merge",
    ),
    path(
        "gallery/people/recluster/",
        PersonClusterReclusterView.as_view(),
        name="person-recluster",
    ),
    path(
        "gallery/people/bulk-delete/",
        PersonClusterBulkDeleteView.as_view(),
        name="person-bulk-delete",
    ),
    path(
        "gallery/people/<uuid:cluster_id>/",
        PersonClusterDetailView.as_view(),
        name="person-detail",
    ),
    path(
        "gallery/faces/<uuid:face_id>/crop/",
        FaceCropView.as_view(),
        name="face-crop",
    ),
]
