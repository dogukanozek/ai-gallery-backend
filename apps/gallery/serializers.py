from django.conf import settings
from rest_framework import serializers


class CheckHashesSerializer(serializers.Serializer):
    """Validates a batch of SHA-256 hashes for pre-upload deduplication."""

    hashes = serializers.ListField(
        child=serializers.RegexField(
            regex=r"^[a-fA-F0-9]{64}$",
            error_messages={"invalid": "Each hash must be a 64-character hex SHA-256 string."},
        ),
        allow_empty=True,
        max_length=settings.HASH_CHECK_MAX_BATCH,
    )

    def validate_hashes(self, value: list[str]) -> list[str]:
        seen = set()
        normalized = []
        for item in value:
            lowered = item.lower()
            if lowered not in seen:
                seen.add(lowered)
                normalized.append(lowered)
        return normalized
