"""Upload limits and file checks.

Each check raises UploadRejected with an HTTP-style code, which the upload
endpoint reports per file in its results list instead of failing the whole
request.
"""

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from python_multipart.exceptions import FormParserError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

from backend import guardrails

# Fixed, not configurable: these are the types the loaders can parse.
ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")
# The PDF header may follow a little leading junk; readers accept it within
# the first 1024 bytes.
PDF_MAGIC = b"%PDF-"
PDF_MAGIC_WINDOW = 1024
MAX_STEM_CHARS = 200
# Per request. The app sends one field, "files"; those past UPLOAD_MAX_FILES get
# their own error each, up to this many.
MAX_FILE_PARTS = 20
MAX_FIELDS = 10
MAX_FIELD_BYTES = 1024
_UNSAFE_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class UploadRejected(Exception):
    """Its message is shown to the client: fixed text and numbers only."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def max_file_bytes() -> int:
    return int(guardrails.UPLOAD_MAX_MB * 1024 * 1024)


def max_request_bytes() -> int:
    """Whole multipart body: every file at the limit, plus room for headers."""
    return max_file_bytes() * guardrails.UPLOAD_MAX_FILES + 1024 * 1024


class _Form(MultiPartParser):
    ended = False

    def on_end(self) -> None:
        self.ended = True  # the closing boundary has come


@asynccontextmanager
async def received_files(request: Request) -> AsyncIterator[list[UploadFile]]:
    """Reads an upload and yields its files. They are closed, which deletes
    them, however this ends: done, refused, unreadable, too slow, the client
    gone or the request cancelled. Starlette closes them only for its own
    parser's errors, and returns no form to close when parse() fails. So this
    uses the parser's private list of the files it opened,
    `MultiPartParser._files_to_close_on_error`: nothing public names them. If
    an upgrade renames it, every upload fails and the upload tests say so."""
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        yield []
        return
    form = _Form(request.headers, request.stream(), max_files=max(MAX_FILE_PARTS, guardrails.UPLOAD_MAX_FILES),
                 max_fields=MAX_FIELDS, max_part_size=MAX_FIELD_BYTES)
    try:
        try:
            fields = await form.parse()
        except (MultiPartException, FormParserError):
            fields = None
        if fields is None or not form.ended:
            raise UploadRejected(400, f"The upload could not be read. Send at most {form.max_files} files at once.")
        yield [f for f in fields.getlist("files") if isinstance(f, UploadFile)]
    finally:
        for file in form._files_to_close_on_error:  # all of them, whatever its name says
            file.close()


def sanitize_filename(filename: str | None) -> tuple[str, str]:
    """(title, extension) from a client-supplied name. Only the last path
    component counts, whichever separator the client used; the title is the
    stem without control characters, never a path."""
    base = re.split(r"[\\/]", filename or "")[-1]
    base = _UNSAFE_CHARS_RE.sub("", base).strip()
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    stem = stem.strip(" .")[:MAX_STEM_CHARS].strip()
    return stem or "untitled", ("." + ext.lower()) if ext else ""


def validate(filename: str | None, content: bytes) -> tuple[str, str]:
    """(title, extension) for an acceptable file, else UploadRejected."""
    title, ext = sanitize_filename(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadRejected(
            415, f"Unsupported file type; allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    if len(content) > max_file_bytes():
        raise UploadRejected(413, f"File is larger than {guardrails.UPLOAD_MAX_MB:g} MB")
    if not content:
        raise UploadRejected(422, "File is empty")
    if ext == ".pdf":
        if PDF_MAGIC not in content[:PDF_MAGIC_WINDOW]:
            raise UploadRejected(415, "Not a PDF file (missing %PDF- header)")
    else:
        if b"\x00" in content:
            raise UploadRejected(415, "Not a text file (contains NUL bytes)")
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            raise UploadRejected(415, "Not a UTF-8 text file") from None
    return title, ext


def max_stored_chunks() -> int:
    """Vectors a chat may hold, with the hidden ones that failed loads left."""
    return 2 * guardrails.UPLOAD_MAX_CHUNKS_PER_SESSION


def check_chunk_budget(existing: int, adding: int) -> None:
    limit = guardrails.UPLOAD_MAX_CHUNKS_PER_SESSION
    if existing + adding > limit:
        raise UploadRejected(
            413,
            f"This thread would exceed its limit of {limit} indexed chunks "
            f"({existing} already, {adding} more). Start a new thread or remove papers.",
        )
