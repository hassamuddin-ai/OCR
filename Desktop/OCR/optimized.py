import os
import re
import random
import tempfile
import time
import uuid
import threading
import ipaddress
import socket
import json
import hashlib
import gc
from base64 import b64encode
from pathlib import Path
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

# =========================================================
# CONFIG
# =========================================================

BASE_DIR               = Path(__file__).resolve().parent
STATIC_DIR             = BASE_DIR / "static"
EXTRACTED_TEXT_DIR     = BASE_DIR / "extracted_text"

SUPPORTED_EXTENSIONS   = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
PDF_EXTENSIONS         = {".pdf"}
WORD_EXTENSIONS        = {".docx"}
LEGACY_WORD_EXTENSIONS = {".doc"}
EXCEL_EXTENSIONS       = {".xlsx", ".xlsm", ".xltx", ".xltm"}

MIME_TYPES = {
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png":  "image/png", 
    ".bmp":  "image/bmp",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
}

MAX_PARALLEL_OCR_PAGES = 4   # lowered from 8 to fit Render's 512MB memory limit
MAX_PDF_PAGES          = 50
PER_PAGE_RETRIES       = 2
GEMINI_TIMEOUT         = 35

# =========================================================
# GEMINI CONFIG
# =========================================================

FREE_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "gemma-3-4b-it",
    "gemma-3-12b-it",
    "gemini-2.5-pro",
    "gemini-pro-latest",
    "gemini-3.1-pro-preview",
]

# Auto-loads however many GEMINI_API_KEY_N entries exist in .env
API_KEYS: list[str] = []
_i = 1
while True:
    _key = os.getenv(f"GEMINI_API_KEY_{_i}")
    if not _key:
        break
    API_KEYS.append(_key)
    _i += 1

# =========================================================
# GROQ CONFIG
# =========================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

GROQ_VISION_MODELS = [
    "llama-3.2-90b-vision-preview",
    "llama-3.2-11b-vision-preview",
]

PROCESSOR_POST_ENDPOINT = os.getenv("PROCESSOR_POST_ENDPOINT", "").strip()
PROCESSOR_GET_ENDPOINT  = os.getenv("PROCESSOR_GET_ENDPOINT", "").strip()


# =========================================================
# HTTP SESSION WITH CONNECTION POOLING + AUTO RETRY
# =========================================================

def _make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["POST", "GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=10,
        pool_maxsize=20,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

_SESSION = _make_session()


# =========================================================
# SSRF PROTECTION
# =========================================================
# Blocks requests to internal/private network addresses (cloud metadata
# endpoints, localhost, internal services, etc). Any normal public URL
# still works fine — this only stops the server being tricked into
# calling addresses that should never be reachable from outside.

def _assert_safe_url(url: str) -> None:
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http/https URLs are allowed.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("URL has no hostname.")

    try:
        resolved = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host: {exc}") from exc

    if not resolved:
        raise ValueError("Could not resolve host.")

    for _, _, _, _, sockaddr in resolved:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local     # covers 169.254.x.x cloud metadata range
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(
                f"Refusing to contact internal/private address ({sockaddr[0]})."
            )


# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(title="Universal Text Extractor", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SendExtractedPayload(BaseModel):
    endpoint: HttpUrl
    text: str 

class ProcessExtractedPayload(BaseModel):
    text: str


class PDFPageLimitError(RuntimeError):
    """Raised when an uploaded PDF exceeds MAX_PDF_PAGES."""
    def __init__(self, total_pages: int, limit: int):
        self.total_pages = total_pages
        self.limit = limit
        super().__init__(
            f"This PDF has {total_pages} pages, which is over the {limit}-page limit. "
            "Please split it into smaller files and upload those instead."
        )


# =========================================================
# BACKGROUND JOB STORE
# =========================================================
# Uses Redis when REDIS_URL is set (recommended for production/Render,
# since job state survives restarts/redeploys and works across multiple
# instances). Falls back to an in-memory dict when REDIS_URL is not set,
# so local development still works without Redis installed.

REDIS_URL = os.getenv("REDIS_URL", "").strip()

_redis_client = None
if REDIS_URL:
    try:
        import redis
        _redis_client = redis.from_url(REDIS_URL, decode_responses=True)
        _redis_client.ping()
        print("✅ Connected to Redis for job storage")
    except Exception as exc:
        print(f"⚠️ Could not connect to Redis ({exc}); falling back to in-memory job store")
        _redis_client = None

_MEMORY_JOBS: dict[str, dict] = {}


def _job_key(job_id: str) -> str:
    return f"job:{job_id}"


def _job_set(job_id: str, data: dict) -> None:
    if _redis_client:
        _redis_client.set(_job_key(job_id), json.dumps(data))
    else:
        _MEMORY_JOBS[job_id] = data


def _job_get(job_id: str) -> dict | None:
    if _redis_client:
        raw = _redis_client.get(_job_key(job_id))
        return json.loads(raw) if raw else None
    return _MEMORY_JOBS.get(job_id)


def _job_exists(job_id: str) -> bool:
    if _redis_client:
        return _redis_client.exists(_job_key(job_id)) > 0
    return job_id in _MEMORY_JOBS


def _job_update(job_id: str, updates: dict) -> None:
    job = _job_get(job_id) or {}
    job.update(updates)
    _job_set(job_id, job)


# Only allow one PDF extraction job to actively run at a time. Without this,
# two people uploading large PDFs simultaneously could stack up enough
# rendered-page memory at once to exceed a 512MB instance's limit. Jobs still
# queue and run in order -- they just won't overlap.
_PDF_JOB_SEMAPHORE = threading.Semaphore(1)


def _run_pdf_job(job_id: str, file_bytes: bytes, original_filename: str) -> None:
    with _PDF_JOB_SEMAPHORE:
        try:
            _job_update(job_id, {"status": "running"})
            text = extract_from_pdf(file_bytes, original_filename, job_id=job_id)
            _job_update(job_id, {"status": "done", "result": text})
        except PDFPageLimitError as exc:
            _job_update(job_id, {"status": "error", "error": str(exc), "error_type": "page_limit"})
        except Exception as exc:
            _job_update(job_id, {"status": "error", "error": str(exc)})


# =========================================================
# GEMINI OCR
# =========================================================

def _extract_with_gemini(path: Path, image_b64: str, mime: str) -> str:
    """Try all Gemini key/model combinations until one succeeds."""
    body = {
        "contents": [{
            "role": "user",
            "parts": [
                {
                    "text": (
                        "You are a strict OCR engine.\n"
                        "Extract text VERBATIM from the image.\n"
                        "Rules:\n"
                        "- Do NOT translate, summarize, or paraphrase\n"
                        "- Do NOT fix spelling or grammar\n"
                        "- Keep Urdu/Arabic exactly as written\n"
                        "- Preserve original line breaks and punctuation\n"
                        "- Preserve repeated words and apparent mistakes\n"
                        "- Ignore diagonal/rotated background watermarks, translucent overlay text, and repeated stamps (e.g. 'CamScanner', 'Not for Sale', publisher/org watermarks like 'PECTAA') — these are NOT part of the page content\n"
                        "- Do NOT include headers like 'Text Extraction:' or 'Final Answer:'\n"
                        "- Do NOT narrate your process or reasoning\n"
                        "- Output ONLY the raw extracted text, nothing else"
                    )
                },
                {"inline_data": {"mime_type": mime, "data": image_b64}},
            ],
        }],
        "generationConfig": {
            "temperature": 0,
            "topP": 0,
            "topK": 1,
            "responseMimeType": "text/plain",
            "maxOutputTokens": 32768,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }

    last_error: Exception | None = None
    rotated_keys = random.sample(API_KEYS, len(API_KEYS))

    for api_index, api_key in enumerate(rotated_keys, start=1):
        for model in FREE_MODELS:
            print(f"🔷 Gemini | API {api_index} | {model}")
            try:
                r = _SESSION.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": api_key},
                    json=body,
                    timeout=GEMINI_TIMEOUT,
                )
                print(f"🌐 {r.status_code}")
                if r.status_code in (429, 503):
                    print("🚫 Rate limited / unavailable")
                    continue
                r.raise_for_status()
                data = r.json()
                text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )
                if text:
                    print("✅ Gemini success")
                    return text
                print("⚠️ Empty response")
            except Exception as exc:
                print(f"❌ Gemini error: {exc}")
                last_error = exc
                continue

    raise RuntimeError(
        f"All Gemini combinations failed: {last_error}"
    ) from last_error


# =========================================================
# GROQ OCR FALLBACK
# =========================================================

def _extract_with_groq(path: Path, image_b64: str, mime: str) -> str:
    """
    Groq vision fallback — extremely fast inference hardware.
    Uses llama-3.2 vision models via Groq's OpenAI-compatible API.
    """
    if not GROQ_API_KEY:
        raise RuntimeError("No GROQ_API_KEY configured.")

    last_error: Exception | None = None

    for model in GROQ_VISION_MODELS:
        print(f"🟠 Groq | {model}")
        try:
            r = _SESSION.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "You are a strict OCR engine.\n"
                                        "Extract text VERBATIM from the image.\n"
                                        "Rules:\n"
                                        "- Do NOT translate, summarize, or paraphrase\n"
                                        "- Do NOT fix spelling or grammar\n"
                                        "- Keep Urdu/Arabic exactly as written\n"
                                        "- Preserve original line breaks and punctuation\n"
                                        "- Preserve repeated words and apparent mistakes\n"
                                        "- Ignore diagonal/rotated background watermarks, translucent overlay text, and repeated stamps (e.g. 'CamScanner', 'Not for Sale', publisher/org watermarks like 'PECTAA') — these are NOT part of the page content\n"
                                        "- Do NOT include headers like 'Text Extraction:' or 'Final Answer:'\n"
                                        "- Do NOT narrate your process or reasoning\n"
                                        "- Output ONLY the raw extracted text, nothing else"
                                    ),
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:{mime};base64,{image_b64}"
                                    },
                                },
                            ],
                        }
                    ],
                    "temperature": 0,
                    "max_tokens": 8192,
                },
                timeout=30,
            )
            print(f"🌐 {r.status_code}")
            if r.status_code == 429:
                print("🚫 Groq rate limited")
                continue
            r.raise_for_status()
            data = r.json()
            text = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if text:
                print("✅ Groq success")
                return text
            print("⚠️ Groq empty response")
        except Exception as exc:
            print(f"❌ Groq error: {exc}")
            last_error = exc
            continue

    raise RuntimeError(f"All Groq models failed: {last_error}") from last_error


# =========================================================
# MASTER OCR FUNCTION
# =========================================================

def _extract_with_ai(path: Path) -> str:
    """
    Master OCR function.
    Tries Gemini first (11 keys x 12 models = 132 combinations).
    Falls back to Groq if everything Gemini fails.
    """
    print(f"\n📸 {path.name}")

    image_b64 = b64encode(path.read_bytes()).decode("utf-8")
    mime = MIME_TYPES.get(path.suffix.lower(), "image/png")

    # --- Try Gemini first ---
    if API_KEYS:
        try:
            return _extract_with_gemini(path, image_b64, mime)
        except RuntimeError as gemini_err:
            print(f"⚠️ Gemini exhausted: {gemini_err}")
            print("🔄 Falling back to Groq...")

    # --- Groq fallback ---
    if GROQ_API_KEY:
        try:
            return _extract_with_groq(path, image_b64, mime)
        except RuntimeError as groq_err:
            print(f"⚠️ Groq exhausted: {groq_err}")

    raise RuntimeError(
        "All providers (Gemini + Groq) failed to extract text from this image."
    )


def _ocr_with_retry(path: Path) -> str:
    """Per-page retry wrapper with backoff."""
    last_err: Exception | None = None
    for attempt in range(1, PER_PAGE_RETRIES + 2):
        try:
            return _extract_with_ai(path)
        except Exception as exc:
            last_err = exc
            if attempt <= PER_PAGE_RETRIES:
                wait = attempt * 3
                print(f"⚠️ Attempt {attempt} failed, retrying in {wait}s...")
                time.sleep(wait)
    raise RuntimeError(
        f"Page failed after {PER_PAGE_RETRIES + 1} attempts: {last_err}"
    ) from last_err


# Known watermark/stamp phrases to strip as a safety net, in case the OCR
# model includes them despite the prompt instruction. Add more phrases here
# as needed (case-insensitive, matches the phrase anywhere in a line).
WATERMARK_PHRASES = [
    "not for sale",
    "pectaa",
]


def _strip_watermarks(text: str) -> str:
    if not text:
        return text
    pattern = re.compile(
        "|".join(re.escape(p) for p in WATERMARK_PHRASES),
        re.IGNORECASE,
    )
    cleaned_lines = []
    for line in text.split("\n"):
        # Drop the line only if a watermark phrase is essentially the whole
        # line (allowing for stray punctuation/whitespace), so we don't
        # accidentally eat a line of real content that merely mentions
        # one of these words in passing.
        stripped = pattern.sub("", line).strip(" -–—|.,:;")
        if pattern.search(line) and len(stripped) <= 3:
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def process_image(path: Path) -> str:
    text = (_ocr_with_retry(path) or "").strip()
    return _strip_watermarks(text)


# =========================================================
# PDF HELPERS
# =========================================================

def _build_output_txt_path(original_filename: str, file_bytes: bytes) -> Path:
    """
    Cache path is keyed by the file's CONTENT hash, not just its name.
    This means:
    - Re-uploading the exact same file -> same cache path -> resumes/reuses
      the existing extraction (fast, as before).
    - Uploading a different/edited/re-scanned file that happens to share the
      same filename -> different hash -> treated as a brand-new file, so you
      never get a stale cached result for content that's actually changed.
    """
    EXTRACTED_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    content_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
    safe_stem = Path(original_filename).stem
    return EXTRACTED_TEXT_DIR / f"{safe_stem}__{content_hash}.txt"

def _read_existing_output(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")

def _last_saved_pdf_page(existing_text: str) -> int:
    matches = re.findall(r"--- Page (\d+) ---", existing_text)
    return max((int(p) for p in matches), default=0)

def _append_page_block(path: Path, block: str) -> None:
    sep = "\n\n" if path.exists() and path.stat().st_size > 0 else ""
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{sep}{block}")

def _write_full_text(path: Path, text: str) -> None:
    path.write_text(text or "", encoding="utf-8")


# =========================================================
# EXTRACTORS
# =========================================================

def _get_native_text_no_diagonal(page) -> str:
    """
    Extract native (born-digital) page text while dropping spans that run
    at a diagonal angle — the near-universal signature of an inserted
    watermark, regardless of what word/logo/org it says.
    Axis-aligned text (normal horizontal or vertical text) is kept as-is.
    """
    raw = page.get_text("dict")
    lines_out: list[str] = []
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1, 0))
            # Axis-aligned lines have one component near 0 (horizontal text:
            # dy≈0; vertical text: dx≈0). Anything else is rotated/diagonal.
            is_axis_aligned = abs(dx) < 0.05 or abs(dy) < 0.05
            if not is_axis_aligned:
                continue
            text = "".join(span.get("text", "") for span in line.get("spans", []))
            if text.strip():
                lines_out.append(text)
    return "\n".join(lines_out).strip()


def _remove_cross_page_repeats(page_texts: dict[int, str], total_pages: int) -> dict[int, str]:
    """
    Removes lines that appear near-identically on most pages — the other
    near-universal signature of a watermark/stamp, regardless of wording.
    Real page content (paragraphs, headings specific to that page) rarely
    repeats verbatim across the whole document; watermarks always do.

    Note: this will also strip genuinely repeated running headers/footers
    (e.g. a page number or a fixed "Chapter 3" header on every page) if
    present, since those look identical to a watermark by this signal
    alone. If you need to keep those, lower REPEAT_THRESHOLD_RATIO or
    exclude short numeric-only lines from removal.
    """
    if total_pages < 3:
        return page_texts  # not enough pages to tell repetition from coincidence

    REPEAT_THRESHOLD_RATIO = 0.6   # appears on 60%+ of pages -> treat as watermark
    MAX_WATERMARK_LINE_LEN = 60    # watermarks are usually short phrases, not paragraphs

    line_counts: dict[str, int] = {}
    for text in page_texts.values():
        seen_this_page = {
            re.sub(r"\s+", " ", ln.strip().lower())
            for ln in text.split("\n") if ln.strip()
        }
        for norm_line in seen_this_page:
            line_counts[norm_line] = line_counts.get(norm_line, 0) + 1

    threshold = max(3, int(total_pages * REPEAT_THRESHOLD_RATIO))
    watermark_lines = {
        ln for ln, count in line_counts.items()
        if count >= threshold and len(ln) <= MAX_WATERMARK_LINE_LEN
    }
    if not watermark_lines:
        return page_texts

    cleaned: dict[int, str] = {}
    for pn, text in page_texts.items():
        kept = [
            ln for ln in text.split("\n")
            if re.sub(r"\s+", " ", ln.strip().lower()) not in watermark_lines
        ]
        cleaned[pn] = "\n".join(kept)
    return cleaned


def _suppress_light_watermarks(image_path: Path, brightness_threshold: int = 195) -> None:
    """
    Removes semi-transparent/light-gray watermark pixels from a rendered
    page image BEFORE it's sent for OCR, by converting pixels lighter than
    `brightness_threshold` to pure white while leaving dark ink untouched.

    This is content-blind: it doesn't need to know the watermark's wording,
    rotation, position, or how many times it repeats. Watermarks are almost
    always rendered as light gray/translucent ink to stay unobtrusive, while
    real printed text is dark. A brightness cut separates the two reliably
    in the vast majority of scanned documents.

    Tune `brightness_threshold` if needed:
    - Lower it (e.g. 170) if watermarks are still leaking through.
    - Raise it (e.g. 210) if faint real text is getting wiped out too.
    """
    from PIL import Image

    with Image.open(image_path) as original:
        gray = original.convert("L")           # grayscale copy
    thresholded = gray.point(lambda p: 255 if p > brightness_threshold else p)
    gray.close()                                # release grayscale copy immediately
    thresholded.convert("RGB").save(image_path)
    thresholded.close()                         # release thresholded copy immediately


def extract_from_pdf(
    file_bytes: bytes,
    original_filename: str,
    job_id: str | None = None,
) -> str:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("Install pymupdf: pip install pymupdf") from exc

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    total_pages = len(doc)

    if total_pages > MAX_PDF_PAGES:
        doc.close()
        raise PDFPageLimitError(total_pages, MAX_PDF_PAGES)

    output_txt_path = _build_output_txt_path(original_filename, file_bytes)
    existing_text   = _read_existing_output(output_txt_path)
    resume_from     = _last_saved_pdf_page(existing_text)
    # Note: page text is NOT also accumulated in a separate in-memory list here.
    # _append_page_block() below already writes each page to disk as it's
    # produced, so at the end we just read the completed file back once,
    # instead of holding the whole document's text in memory twice at once.

    # Overall page-level progress (native + OCR combined), relative to the
    # whole document — this is what the UI polls to draw the progress bar.
    pages_done = resume_from
    if job_id and _job_exists(job_id):
        _job_update(job_id, {"progress": f"{pages_done}/{total_pages}"})

    def _bump_progress() -> None:
        nonlocal pages_done
        pages_done += 1
        if job_id and _job_exists(job_id):
            _job_update(job_id, {"progress": f"{pages_done}/{total_pages}"})

    try:
        if resume_from >= total_pages:
            print(f"✅ Already complete ({total_pages} pages)")
            return existing_text.strip()

        page_texts: dict[int, str] = {}
        pages_needing_ocr: dict[int, Path] = {}

        # STEP 1: Native text (diagonal watermark text excluded) + render scanned pages to temp images
        for page_number in range(resume_from, total_pages):
            page   = doc.load_page(page_number)
            native = _get_native_text_no_diagonal(page)
            if native:
                page_texts[page_number] = native
                _bump_progress()
                continue
            pix = page.get_pixmap(alpha=False, matrix=fitz.Matrix(1.3, 1.3))
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                temp_path = Path(tmp.name)
            pix.save(str(temp_path))
            pix = None  # release the rendered page buffer immediately, don't wait for GC
            try:
                _suppress_light_watermarks(temp_path)
            except Exception as exc:
                print(f"⚠️ Watermark suppression skipped for page {page_number + 1}: {exc}")
            pages_needing_ocr[page_number] = temp_path
            print(f"🖼 Queued page {page_number + 1}/{total_pages}")

        # STEP 2: Parallel OCR
        if pages_needing_ocr:
            total_ocr = len(pages_needing_ocr)
            print(f"🚀 OCR-ing {total_ocr} pages, {MAX_PARALLEL_OCR_PAGES} at a time...")

            def _ocr_one(page_number: int, image_path: Path) -> tuple[int, str]:
                try:
                    return page_number, (process_image(image_path) or "").strip()
                finally:
                    if image_path.exists():
                        image_path.unlink()

            with ThreadPoolExecutor(max_workers=MAX_PARALLEL_OCR_PAGES) as executor:
                futures = {
                    executor.submit(_ocr_one, pn, ip): pn
                    for pn, ip in pages_needing_ocr.items()
                }
                for future in as_completed(futures):
                    pn = futures[future]
                    try:
                        page_number, text = future.result()
                        page_texts[page_number] = text
                    except Exception as exc:
                        print(f"❌ Page {pn + 1} permanently failed: {exc}")
                        page_texts[pn] = ""
                    _bump_progress()
                    print(f"   ✓ {pages_done}/{total_pages} done")
                    gc.collect()  # release the finished page's image/base64 buffers promptly

            gc.collect()  # final sweep after the whole batch finishes

        # Strip lines that repeat near-identically across most pages just
        # processed — the general watermark signal that doesn't depend on
        # knowing the watermark's wording in advance.
        page_texts = _remove_cross_page_repeats(page_texts, len(page_texts))

        # STEP 3: Write in page order (disk only — not also kept in memory)
        for page_number in range(resume_from, total_pages):
            actual_page = page_number + 1
            page_text   = page_texts.get(page_number, "")
            formatted   = f"--- Page {actual_page} ---\n{page_text}"
            _append_page_block(output_txt_path, formatted)

    finally:
        doc.close()

    return _read_existing_output(output_txt_path).strip()


def extract_from_docx(file_bytes: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("Install python-docx") from exc
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp.write(file_bytes)
        temp_path = Path(tmp.name)
    try:
        doc = Document(str(temp_path))
        return "\n".join(
            p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()
        )
    finally:
        if temp_path.exists():
            temp_path.unlink()


def extract_from_doc(file_bytes: bytes) -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        doc_path = Path(tmp_dir) / "input.doc"
        txt_path = Path(tmp_dir) / "output.txt"
        doc_path.write_bytes(file_bytes)
        try:
            import win32com.client
        except ImportError as exc:
            raise RuntimeError("Install pywin32 for .doc support on Windows.") from exc
        word = document = None
        try:
            word = win32com.client.DispatchEx("Word.Application")
            word.Visible = False
            word.DisplayAlerts = 0
            document = word.Documents.Open(str(doc_path))
            document.SaveAs(str(txt_path), FileFormat=7)
        finally:
            if document:
                try: document.Close(False)
                except: pass
            if word:
                try: word.Quit()
                except: pass
        for enc in ("utf-16", "utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                content = txt_path.read_text(encoding=enc).strip()
                if content:
                    return content
            except UnicodeError:
                continue
        return txt_path.read_text(encoding="utf-8", errors="ignore").strip()


def extract_from_excel(file_bytes: bytes) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("Install openpyxl") from exc
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp.write(file_bytes)
        temp_path = Path(tmp.name)
    try:
        wb = load_workbook(str(temp_path), data_only=True)
        parts: list[str] = []
        for sheet in wb.worksheets:
            parts.append(f"--- Sheet: {sheet.title} ---")
            for row in sheet.iter_rows(values_only=True):
                cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts).strip()
    finally:
        if temp_path.exists():
            temp_path.unlink()


# =========================================================
# ROUTES
# =========================================================

@app.get("/")
async def home() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/extract")
async def extract_text(file: UploadFile = File(...)) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")
    suffix  = Path(file.filename).suffix.lower()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file.")

    output_txt_path = _build_output_txt_path(file.filename, content)

    try:
        if suffix in SUPPORTED_EXTENSIONS:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(content)
                temp_path = Path(tmp.name)
            try:
                text = process_image(temp_path)
            finally:
                if temp_path.exists():
                    temp_path.unlink()
            _write_full_text(output_txt_path, text)

        elif suffix in PDF_EXTENSIONS:
            text = extract_from_pdf(content, file.filename)

        elif suffix in WORD_EXTENSIONS:
            text = extract_from_docx(content)
            _write_full_text(output_txt_path, text)

        elif suffix in LEGACY_WORD_EXTENSIONS:
            text = extract_from_doc(content)
            _write_full_text(output_txt_path, text)

        elif suffix in EXCEL_EXTENSIONS:
            text = extract_from_excel(content)
            _write_full_text(output_txt_path, text)

        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file. Use image, PDF, DOC/DOCX, or XLSX."
            )

    except HTTPException:
        raise
    except PDFPageLimitError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}") from exc

    return JSONResponse({
        "filename":        file.filename,
        "characters":      len(text or ""),
        "text":            text or "",
        "structured_rows": [],
        "table_html":      [],
    })


@app.post("/api/extract-pdf-job")
async def extract_pdf_job(file: UploadFile = File(...)) -> JSONResponse:
    """
    Non-blocking endpoint for large PDFs.
    Returns a job_id immediately.
    Poll GET /api/extract-pdf-job/{job_id} for status and result.
    Use this instead of /api/extract when you get 'Failed to fetch' on big PDFs.
    """
    if not file.filename or Path(file.filename).suffix.lower() not in PDF_EXTENSIONS:
        raise HTTPException(status_code=400, detail="PDF files only.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file.")

    job_id = str(uuid.uuid4())
    _job_set(job_id, {"status": "queued", "progress": "0/0", "result": None, "error": None, "error_type": None})

    threading.Thread(
        target=_run_pdf_job,
        args=(job_id, content, file.filename),
        daemon=True,
    ).start()

    return JSONResponse({"job_id": job_id, "status": "queued"})


@app.get("/api/extract-pdf-job/{job_id}")
async def get_pdf_job_status(job_id: str) -> JSONResponse:
    job = _job_get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    resp: dict = {"status": job["status"], "progress": job.get("progress", "")}
    if job["status"] == "done":
        resp["text"]       = job["result"]
        resp["characters"] = len(job["result"] or "")
    elif job["status"] == "error":
        resp["error"] = job["error"]
        if job.get("error_type"):
            resp["error_type"] = job["error_type"]
    return JSONResponse(resp)


@app.post("/api/send-extracted")
async def send_extracted_text(payload: SendExtractedPayload) -> JSONResponse:
    try:
        _assert_safe_url(str(payload.endpoint))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        r = _SESSION.post(
            str(payload.endpoint),
            json={"text": payload.text},
            timeout=30,
            allow_redirects=False,
        )
        r.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Failed to send: {exc}") from exc
    try:
        rd = r.json()
    except ValueError:
        rd = r.text
    return JSONResponse({
        "endpoint":    str(payload.endpoint),
        "status_code": r.status_code,
        "response":    rd,
    })


@app.get("/api/fetch-data")
async def fetch_data(endpoint: HttpUrl) -> JSONResponse:
    try:
        _assert_safe_url(str(endpoint))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        r = _SESSION.get(str(endpoint), timeout=30, allow_redirects=False)
        r.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch: {exc}") from exc
    try:
        data = r.json()
    except ValueError:
        data = {"raw": r.text}
    return JSONResponse({
        "endpoint":    str(endpoint),
        "status_code": r.status_code,
        "data":        data,
    })


@app.post("/api/process-extracted")
async def process_extracted(payload: ProcessExtractedPayload) -> JSONResponse:
    if not PROCESSOR_POST_ENDPOINT or not PROCESSOR_GET_ENDPOINT:
        raise HTTPException(
            status_code=500,
            detail="Missing PROCESSOR_POST_ENDPOINT or PROCESSOR_GET_ENDPOINT in environment.",
        )
    try:
        post_r = _SESSION.post(
            PROCESSOR_POST_ENDPOINT,
            json={"text": payload.text},
            timeout=30,
        )
        post_r.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Failed sending to processor: {exc}") from exc

    last_error: Exception | None = None
    for _ in range(12):
        try:
            get_r = _SESSION.get(PROCESSOR_GET_ENDPOINT, timeout=30)
            get_r.raise_for_status()
            try:
                processed_data = get_r.json()
            except ValueError:
                processed_data = {"raw": get_r.text}
            return JSONResponse({
                "post_endpoint":  PROCESSOR_POST_ENDPOINT,
                "get_endpoint":   PROCESSOR_GET_ENDPOINT,
                "processed_data": processed_data,
            })
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(1)

    raise HTTPException(
        status_code=504,
        detail=f"Processor timed out: {last_error}"
    )
