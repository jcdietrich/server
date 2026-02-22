"""
yt-dlp Music Provider for Music Assistant.

Provides audio playback from YouTube, SoundCloud, Bandcamp, and 1000+ other sites
supported by yt-dlp. This provider focuses on URL-based playback and YouTube search.

Unlike the ytmusic provider which requires YouTube Music Premium, this provider
works with any yt-dlp supported URL without requiring authentication (though
cookies can be provided for age-restricted or premium content).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile
from typing import TYPE_CHECKING, Any

from music_assistant_models.config_entries import ConfigEntry, ConfigValueType
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    ImageType,
    MediaType,
    ProviderFeature,
    StreamType,
)
from music_assistant_models.errors import MediaNotFoundError, UnplayableMediaError
from music_assistant_models.media_items import (
    AudioFormat,
    ItemMapping,
    MediaItemImage,
    ProviderMapping,
    SearchResults,
    Track,
)
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.controllers.cache import use_cache
from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType


_LOGGER = logging.getLogger(__name__)

CONF_COOKIE = "cookie"
CONF_PREFER_FORMAT = "prefer_format"

# Supported features for this provider
SUPPORTED_FEATURES = {
    ProviderFeature.SEARCH,
    # No library features - this is a URL/search-based provider
}

# Audio format preferences
FORMAT_OPTIONS = {
    "best": "Best available quality",
    "m4a": "M4A (AAC)",
    "opus": "Opus (WebM)",
    "mp3": "MP3",
}

# URL patterns that yt-dlp can handle (subset of most common)
YTDLP_URL_PATTERNS = [
    r"(?:https?://)?(?:www\.)?youtube\.com/watch\?v=[\w-]+",
    r"(?:https?://)?(?:www\.)?youtu\.be/[\w-]+",
    r"(?:https?://)?(?:www\.)?soundcloud\.com/[\w-]+/[\w-]+",
    r"(?:https?://)?(?:www\.)?bandcamp\.com/",
    r"(?:https?://)?[\w-]+\.bandcamp\.com/",
    r"(?:https?://)?(?:www\.)?vimeo\.com/\d+",
    r"(?:https?://)?(?:www\.)?twitch\.tv/",
    r"(?:https?://)?(?:www\.)?dailymotion\.com/",
    r"(?:https?://)?(?:www\.)?mixcloud\.com/",
]


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> ProviderInstanceType:
    """Initialize provider(instance) with given configuration."""
    return YtdlpProvider(mass, manifest, config, SUPPORTED_FEATURES)


async def get_config_entries(
    mass: MusicAssistant,
    instance_id: str | None = None,
    action: str | None = None,
    values: dict[str, ConfigValueType] | None = None,
) -> tuple[ConfigEntry, ...]:
    """Return Config entries to setup this provider."""
    # ruff: noqa: ARG001
    return (
        ConfigEntry(
            key=CONF_COOKIE,
            type=ConfigEntryType.SECURE_STRING,
            label="Browser Cookie (optional)",
            required=False,
            description="Netscape-format cookie for accessing age-restricted or "
            "premium content. Export from your browser using a cookie extension.",
        ),
        ConfigEntry(
            key=CONF_PREFER_FORMAT,
            type=ConfigEntryType.STRING,
            label="Preferred Audio Format",
            required=False,
            default_value="best",
            options=tuple(
                ConfigEntry(key=k, label=v, type=ConfigEntryType.LABEL)
                for k, v in FORMAT_OPTIONS.items()
            ),
            description="Preferred audio format when multiple are available.",
        ),
    )


class YtdlpProvider(MusicProvider):
    """yt-dlp Music Provider for Music Assistant."""

    _yt_dlp = None
    _cookie: str | None = None
    _prefer_format: str = "best"

    async def handle_async_init(self) -> None:
        """Set up the yt-dlp provider."""
        # Import yt-dlp
        self._yt_dlp = await asyncio.to_thread(self._import_ytdlp)
        if not self._yt_dlp:
            raise UnplayableMediaError("Failed to import yt-dlp")

        # Get config values
        self._cookie = self.config.get_value(CONF_COOKIE)
        self._prefer_format = self.config.get_value(CONF_PREFER_FORMAT) or "best"

        # Reduce yt-dlp logging noise
        logging.getLogger("yt_dlp").setLevel(logging.WARNING)

        self.logger.info("yt-dlp provider initialized (format: %s)", self._prefer_format)

    def _import_ytdlp(self):
        """Import yt-dlp module (sync, run in thread)."""
        try:
            import yt_dlp  # noqa: PLC0415
            return yt_dlp
        except ImportError:
            self.logger.error("yt-dlp is not installed")
            return None

    @property
    def is_streaming_provider(self) -> bool:
        """Return True if the provider is a streaming provider."""
        return True

    @use_cache(3600)  # Cache search results for 1 hour
    async def search(
        self,
        search_query: str,
        media_types: list[MediaType],
        limit: int = 10,
    ) -> SearchResults:
        """
        Perform search on yt-dlp supported sites.

        If the query is a URL, extract info directly.
        Otherwise, search YouTube.
        """
        results = SearchResults()

        # Only support track searches for now
        if MediaType.TRACK not in media_types:
            return results

        # Check if query is a URL
        is_url = any(re.match(pattern, search_query) for pattern in YTDLP_URL_PATTERNS)

        if is_url:
            # Direct URL - extract info
            track = await self._get_track_from_url(search_query)
            if track:
                results.tracks.append(track)
        else:
            # Search YouTube
            tracks = await self._search_youtube(search_query, limit)
            results.tracks.extend(tracks)

        return results

    async def _search_youtube(self, query: str, limit: int = 10) -> list[Track]:
        """Search YouTube for tracks."""
        search_url = f"ytsearch{limit}:{query}"
        return await asyncio.to_thread(self._search_youtube_sync, search_url, limit)

    def _search_youtube_sync(self, search_url: str, limit: int) -> list[Track]:
        """Search YouTube synchronously."""
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "skip_download": True,
        }

        if self._cookie:
            ydl_opts["cookiefile"] = self._write_cookie_file()

        tracks = []
        try:
            with self._yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(search_url, download=False)
                if not info:
                    return tracks

                entries = info.get("entries", [])
                for entry in entries[:limit]:
                    if not entry:
                        continue
                    track = self._parse_track_info(entry)
                    if track:
                        tracks.append(track)

        except Exception as err:
            self.logger.error("YouTube search failed: %s", err)

        return tracks

    async def _get_track_from_url(self, url: str) -> Track | None:
        """Get track info from a URL."""
        return await asyncio.to_thread(self._get_track_from_url_sync, url)

    def _get_track_from_url_sync(self, url: str) -> Track | None:
        """Extract URL info synchronously."""
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": False,
            "skip_download": True,
        }

        if self._cookie:
            ydl_opts["cookiefile"] = self._write_cookie_file()

        try:
            with self._yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info:
                    return self._parse_track_info(info, full_info=True)
        except Exception as err:
            self.logger.error("Failed to extract info from URL %s: %s", url, err)

        return None

    def _parse_track_info(self, info: dict[str, Any], full_info: bool = False) -> Track | None:
        """Parse yt-dlp info dict into a Track object."""
        item_id = info.get("id")
        if not item_id:
            return None

        title = info.get("title", "Unknown")
        artist = info.get("uploader") or info.get("channel") or info.get("artist") or "Unknown"
        duration = info.get("duration") or 0
        thumbnail = info.get("thumbnail")

        # Build the track
        track = Track(
            item_id=item_id,
            provider=self.instance_id,
            name=title,
            duration=int(duration),
            provider_mappings={
                ProviderMapping(
                    item_id=item_id,
                    provider_domain=self.domain,
                    provider_instance=self.instance_id,
                    available=True,
                    url=info.get("webpage_url") or info.get("url"),
                    audio_format=AudioFormat(
                        content_type=ContentType.UNKNOWN,
                    ),
                )
            },
        )

        # Add artist as ItemMapping
        if artist and artist != "Unknown":
            track.artists.append(
                ItemMapping(
                    item_id=artist,
                    provider=self.instance_id,
                    name=artist,
                    media_type=MediaType.ARTIST,
                )
            )

        # Add thumbnail
        if thumbnail:
            track.metadata.images = [
                MediaItemImage(
                    type=ImageType.THUMB,
                    path=thumbnail,
                    provider=self.instance_id,
                    remotely_accessible=True,
                )
            ]

        return track

    async def get_track(self, prov_track_id: str) -> Track:
        """Get full track details by id."""
        # For yt-dlp, the track ID is typically a video ID
        # Try to construct a YouTube URL first
        url = f"https://www.youtube.com/watch?v={prov_track_id}"
        track = await self._get_track_from_url(url)
        if track:
            return track
        raise MediaNotFoundError(f"Track not found: {prov_track_id}")

    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        """Get stream details for a track."""
        # Extract the actual stream URL
        stream_info = await asyncio.to_thread(self._get_stream_url_sync, item_id)

        if not stream_info:
            raise UnplayableMediaError(f"Could not get stream for: {item_id}")

        stream_url = stream_info.get("url")
        if not stream_url:
            raise UnplayableMediaError(f"No stream URL found for: {item_id}")

        # Determine content type
        ext = stream_info.get("ext", "")
        acodec = stream_info.get("acodec", "")
        content_type = self._get_content_type(ext, acodec)

        return StreamDetails(
            provider=self.instance_id,
            item_id=item_id,
            audio_format=AudioFormat(
                content_type=content_type,
                sample_rate=stream_info.get("asr", 44100),
                bit_depth=16,
                bit_rate=stream_info.get("abr", 128),
            ),
            media_type=MediaType.TRACK,
            stream_type=StreamType.HTTP,
            path=stream_url,
            allow_seek=True,
            can_seek=True,
        )

    def _get_stream_url_sync(self, item_id: str) -> dict[str, Any] | None:
        """Get stream URL synchronously."""
        # Build format selector based on preference
        format_map = {
            "best": "bestaudio/best",
            "m4a": "bestaudio[ext=m4a]/bestaudio/best",
            "opus": "bestaudio[acodec^=opus]/bestaudio/best",
            "mp3": "bestaudio[ext=mp3]/bestaudio/best",
        }
        format_spec = format_map.get(self._prefer_format, "bestaudio/best")

        ydl_opts = {
            "format": format_spec,
            "quiet": True,
            "no_warnings": True,
            "extract_flat": False,
            "skip_download": True,
        }

        if self._cookie:
            ydl_opts["cookiefile"] = self._write_cookie_file()

        # Try YouTube URL first
        url = f"https://www.youtube.com/watch?v={item_id}"

        try:
            with self._yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    return None

                # Get the selected format
                if "url" in info:
                    return info
                if "formats" in info:
                    # Find best audio format
                    audio_formats = [
                        f for f in info["formats"]
                        if f.get("acodec") != "none" and f.get("vcodec") in ("none", None)
                    ]
                    if audio_formats:
                        # Sort by bitrate
                        audio_formats.sort(key=lambda f: f.get("abr") or 0, reverse=True)
                        return audio_formats[0]
                    # Fallback to any format with audio
                    for fmt in reversed(info["formats"]):
                        if fmt.get("acodec") != "none":
                            return fmt

        except Exception as err:
            self.logger.error("Failed to get stream URL for %s: %s", item_id, err)

        return None

    def _get_content_type(self, ext: str, acodec: str) -> ContentType:
        """Determine content type from format info."""
        if ext == "m4a" or acodec.startswith("mp4a"):
            return ContentType.AAC
        if ext == "webm" or acodec.startswith("opus"):
            return ContentType.OGG
        if ext == "mp3":
            return ContentType.MP3
        if ext == "flac":
            return ContentType.FLAC
        return ContentType.UNKNOWN

    def _write_cookie_file(self) -> str:
        """Write cookie to a temp file and return path."""
        if not self._cookie:
            return ""

        # Create temp file for cookie
        fd, path = tempfile.mkstemp(suffix=".txt", prefix="ytdlp_cookie_")
        try:
            os.write(fd, self._cookie.encode())
        finally:
            os.close(fd)

        return path
