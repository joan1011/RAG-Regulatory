"""
Downloads regulatory source documents (PDF and HTML) defined in document_sources.yaml.

Design decisions:
- Spoofed browser User-Agent: BIS and BaFIN servers block Python's default urllib UA.
- tenacity exponential backoff: regulatory servers rate-limit aggressively.
- SHA-256 checksum sidecar files: skip re-downloading unchanged documents (idempotent).
- Streams large PDFs: BIS Basel Framework is ~1,600 pages / ~30 MB.
- Validates PDF magic bytes (%PDF) to catch HTML error pages saved as .pdf.
"""

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
import yaml
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,text/html,application/xhtml+xml,*/*;q=0.9",
    "Accept-Language": "en-US,en;q=0.9,de;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
}

RAW_DATA_ROOT = Path("data/raw")


@dataclass
class DownloadResult:
    source_id: str
    path: Path | None
    success: bool
    skipped: bool = False  # True if checksum matched — file already current
    error: str | None = None
    file_size_bytes: int = 0


@dataclass
class DownloadSummary:
    total: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0
    results: list[DownloadResult] = field(default_factory=list)


class DocumentDownloader:
    """Downloads all documents from document_sources.yaml into data/raw/{authority}/."""

    def __init__(self, sources_config_path: str = "config/document_sources.yaml"):
        with open(sources_config_path) as f:
            self._config = yaml.safe_load(f)
        self._session = requests.Session()
        self._session.headers.update(BROWSER_HEADERS)

    def download_all(self, dry_run: bool = False, source_filter: str | None = None) -> DownloadSummary:
        """
        Download all sources defined in document_sources.yaml.

        Args:
            dry_run: If True, just log what would be downloaded without downloading.
            source_filter: If set, only download sources matching this authority key.
        """
        summary = DownloadSummary()

        for authority, docs in self._config["sources"].items():
            if source_filter and authority != source_filter:
                continue

            dest_dir = RAW_DATA_ROOT / authority
            dest_dir.mkdir(parents=True, exist_ok=True)

            for doc in docs:
                summary.total += 1
                source_id = doc["id"]
                url = doc["url"]
                doc_type = doc["type"]

                logger.info(f"[{source_id}] Processing: {doc['name']}")

                if dry_run:
                    logger.info(f"  DRY RUN — would download {url}")
                    summary.skipped += 1
                    continue

                try:
                    if doc_type == "pdf":
                        result = self._download_pdf(source_id, url, dest_dir)
                    elif doc_type == "html":
                        result = self._download_html(source_id, url, dest_dir)
                    else:
                        logger.warning(f"  Unknown type '{doc_type}', skipping")
                        result = DownloadResult(source_id=source_id, path=None, success=False,
                                                error=f"Unknown type: {doc_type}")

                    summary.results.append(result)
                    if result.success:
                        if result.skipped:
                            summary.skipped += 1
                            logger.info(f"  SKIPPED (checksum unchanged): {result.path}")
                        else:
                            summary.succeeded += 1
                            logger.success(f"  Downloaded {result.file_size_bytes/1024:.1f} KB → {result.path}")
                    else:
                        summary.failed += 1
                        logger.error(f"  FAILED: {result.error}")

                except Exception as e:
                    summary.failed += 1
                    result = DownloadResult(source_id=source_id, path=None, success=False, error=str(e))
                    summary.results.append(result)
                    logger.error(f"  EXCEPTION: {e}")

                # Polite delay between requests to avoid rate-limiting
                time.sleep(1.5)

        logger.info(
            f"\nDownload complete: {summary.succeeded} succeeded, "
            f"{summary.skipped} skipped (up-to-date), {summary.failed} failed"
        )
        return summary

    @retry(
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _download_pdf(self, source_id: str, url: str, dest_dir: Path) -> DownloadResult:
        dest_path = dest_dir / f"{source_id}.pdf"
        checksum_path = dest_dir / f"{source_id}.sha256"

        response = self._session.get(url, stream=True, timeout=120)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if "html" in content_type and "pdf" not in content_type:
            # Some servers redirect to an HTML error page
            raise ValueError(f"Expected PDF but got Content-Type: {content_type}")

        # Stream into memory for checksum + write
        chunks = []
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                chunks.append(chunk)
        content = b"".join(chunks)

        # Validate PDF magic bytes
        if not content.startswith(b"%PDF"):
            raise ValueError(f"File does not start with %PDF magic bytes (got: {content[:8]})")

        # Checksum deduplication
        new_checksum = hashlib.sha256(content).hexdigest()
        if checksum_path.exists() and dest_path.exists():
            existing_checksum = checksum_path.read_text().strip()
            if existing_checksum == new_checksum:
                return DownloadResult(
                    source_id=source_id, path=dest_path, success=True,
                    skipped=True, file_size_bytes=len(content)
                )

        dest_path.write_bytes(content)
        checksum_path.write_text(new_checksum)

        return DownloadResult(
            source_id=source_id, path=dest_path, success=True, file_size_bytes=len(content)
        )

    @retry(
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _download_html(self, source_id: str, url: str, dest_dir: Path) -> DownloadResult:
        dest_path = dest_dir / f"{source_id}.html"
        checksum_path = dest_dir / f"{source_id}.sha256"

        response = self._session.get(url, timeout=60)
        response.raise_for_status()

        content = response.content
        new_checksum = hashlib.sha256(content).hexdigest()

        if checksum_path.exists() and dest_path.exists():
            existing_checksum = checksum_path.read_text().strip()
            if existing_checksum == new_checksum:
                return DownloadResult(
                    source_id=source_id, path=dest_path, success=True,
                    skipped=True, file_size_bytes=len(content)
                )

        dest_path.write_bytes(content)
        checksum_path.write_text(new_checksum)

        return DownloadResult(
            source_id=source_id, path=dest_path, success=True, file_size_bytes=len(content)
        )
