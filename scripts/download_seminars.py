#!/usr/bin/env python
"""
Utility to download Gilles Deleuze seminar PDFs from the Purdue CLA Full Index.

The script crawls the index page, visits each lecture entry, extracts PDF links,
and saves English and French files into language-specific folders under
``data/raw/seminars`` by default.

Example usage:

    uv run python scripts/download_seminars.py \
        --output data/raw/seminars \
        --languages english french

Use ``--dry-run`` to print the planned downloads without fetching files.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

DEFAULT_INDEX_URL = "https://deleuze.cla.purdue.edu/full-index/"
USER_AGENT = "DeleuzeAI-RAG/1.0 (+https://github.com/simonkral1/Deleuze-AI)"
LANGUAGE_KEYS = {
    "english": ("english", "anglais", "btn-en", "dl_en", "_en"),
    "french": ("french", "français", "francais", "btn-fr", "dl_fr", "_fr"),
}


@dataclass(frozen=True)
class PdfLink:
    """Representation of a PDF resource discovered on a lecture page."""

    lecture_url: str
    lecture_slug: str
    href: str
    language: str
    label: str

    def filename(self) -> str:
        """Return a deterministic filename combining slug and original name."""
        path = urlparse(self.href).path
        original = Path(path).name or "download.pdf"
        return f"{self.lecture_slug}_{original}"


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(levelname)s: %(message)s",
        level=level,
    )


def fetch_html(session: requests.Session, url: str) -> BeautifulSoup:
    logging.debug("Fetching %s", url)
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def collect_lecture_urls(index_soup: BeautifulSoup, index_url: str) -> List[str]:
    urls = set()
    for anchor in index_soup.find_all("a", href=True):
        href = anchor["href"]
        if "/lecture/" not in href:
            continue
        absolute = urljoin(index_url, href)
        urls.add(absolute.rstrip("/"))
    lecture_urls = sorted(urls)
    logging.info("Discovered %d lecture pages", len(lecture_urls))
    return lecture_urls


def classify_language(text_blob: str, href: str, classes: Iterable[str]) -> Optional[str]:
    haystacks = [text_blob.lower(), href.lower(), " ".join(classes).lower()]
    combined = " ".join(haystacks)
    for language, needles in LANGUAGE_KEYS.items():
        if any(needle in combined for needle in needles):
            return language
    return None


def extract_pdf_links(session: requests.Session, lecture_url: str, languages: Sequence[str]) -> List[PdfLink]:
    soup = fetch_html(session, lecture_url)
    slug = lecture_url.rstrip("/").split("/")[-1]
    links: List[PdfLink] = []
    seen: Dict[Tuple[str, str], PdfLink] = {}

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        if ".pdf" not in href.lower():
            continue
        absolute = urljoin(lecture_url, href)
        label = " ".join(anchor.stripped_strings)
        text_blob = " ".join(
            filter(
                None,
                [
                    label,
                    anchor.get("title", ""),
                ],
            )
        )
        lang = classify_language(text_blob, absolute, anchor.get("class", []))
        if not lang or lang not in languages:
            continue
        key = (lang, absolute)
        if key in seen:
            continue
        link = PdfLink(
            lecture_url=lecture_url,
            lecture_slug=slug,
            href=absolute,
            language=lang,
            label=label or Path(urlparse(absolute).path).name,
        )
        links.append(link)
        seen[key] = link
    return links


def download_pdf(session: requests.Session, link: PdfLink, output_dir: Path, dry_run: bool) -> Optional[Path]:
    target_dir = output_dir / link.language
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / link.filename()

    if target_file.exists():
        logging.debug("Skipping existing file %s", target_file)
        return target_file

    if dry_run:
        logging.info("[dry-run] Would download %s -> %s", link.href, target_file)
        return None

    logging.info("Downloading %s (%s)", link.href, link.language)
    with session.get(link.href, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        tmp_path = target_file.with_suffix(target_file.suffix + ".part")
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    handle.write(chunk)
        tmp_path.replace(target_file)
    return target_file


def run(
    index_url: str,
    output: Path,
    languages: Sequence[str],
    delay: float,
    dry_run: bool,
    limit: Optional[int],
) -> None:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    index_soup = fetch_html(session, index_url)
    lecture_urls = collect_lecture_urls(index_soup, index_url)
    if limit is not None:
        lecture_urls = lecture_urls[:limit]
        logging.info("Limiting to first %d lectures", limit)

    total_links: List[PdfLink] = []
    for idx, lecture_url in enumerate(lecture_urls, start=1):
        logging.debug("Processing lecture %d/%d: %s", idx, len(lecture_urls), lecture_url)
        try:
            pdf_links = extract_pdf_links(session, lecture_url, languages)
        except requests.HTTPError as exc:
            logging.error("Failed to fetch %s: %s", lecture_url, exc)
            continue
        total_links.extend(pdf_links)
        if delay:
            time.sleep(delay)

    logging.info("Collected %d PDF links matching languages %s", len(total_links), ", ".join(languages))

    downloaded = 0
    for link in total_links:
        try:
            result = download_pdf(session, link, output, dry_run=dry_run)
            if result:
                downloaded += 1
        except requests.HTTPError as exc:
            logging.error("Download failed for %s: %s", link.href, exc)
        if delay:
            time.sleep(delay)

    suffix = " (dry run)" if dry_run else ""
    logging.info("Completed%s: %d files saved under %s", suffix, downloaded, output)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Deleuze seminar PDFs by language.")
    parser.add_argument(
        "--index-url",
        default=DEFAULT_INDEX_URL,
        help="Full Index page to crawl (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/seminars"),
        help="Destination root directory (default: %(default)s)",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["english", "french"],
        choices=sorted(LANGUAGE_KEYS.keys()),
        help="Languages to download (default: %(default)s)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.25,
        help="Delay (seconds) between requests to avoid overwhelming the server (default: %(default)s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of lecture pages to crawl (for testing).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Collect and report files without downloading.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    configure_logging(args.verbose)
    run(
        index_url=args.index_url,
        output=args.output,
        languages=args.languages,
        delay=args.delay,
        dry_run=args.dry_run,
        limit=args.limit,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.warning("Interrupted by user")
        sys.exit(1)

