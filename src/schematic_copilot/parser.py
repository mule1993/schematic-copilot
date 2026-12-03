import hashlib
import json
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from schematic_copilot.config import Settings, get_settings

SCHEMA_VERSION = "1.0.0"

EXTRACTION_SYSTEM_PROMPT = """
You are an industrial electrical engineering schematic parser.
Inspect the schematic sheet image carefully and extract all clearly legible
components and sheet metadata.
Do not invent component designations, ratings, or terminal labels that are not visible.
If a value is unclear or absent, set it to null.
""".strip()


class SchematicComponent(BaseModel):
    """Structured representation of a single electrical component on a sheet."""

    designator: str = Field(
        ...,
        description="Reference tag such as -F121, -M121, -X40, or -T101.",
    )
    category: str = Field(
        ...,
        description=(
            "Component class such as breaker, motor, "
            "terminal, relay, or sensor."
        ),
    )
    description: str | None = Field(
        default=None,
        description=(
            "Component label, current rating, cable spec, "
            "or functional note if shown."
        ),
    )
    terminals: list[str] = Field(
        default_factory=list,
        description=(
            "Visible pin, terminal, or wire identifiers "
            "associated with the component."
        ),
    )


class SchematicPageExtraction(BaseModel):
    """Validated structured output extracted from a single schematic page."""

    sheet_title: str | None = Field(
        default=None,
        description="Title block or sheet name if visible.",
    )
    drawing_number: str | None = Field(
        default=None,
        description="Drawing or document number if visible.",
    )
    components: list[SchematicComponent] = Field(
        default_factory=list,
        description="Electrical components extracted from the page.",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="Key diagnostic or engineering notes printed on the sheet.",
    )


class ExtractionProvenance(BaseModel):
    """Traceability metadata for a single schematic extraction artifact."""

    schema_version: str = SCHEMA_VERSION
    extracted_at_utc: str
    latency_ms: float = Field(ge=0.0)
    model_id: str
    temperature: float
    render_dpi: int | None = Field(default=None, ge=1)
    page_index: int | None = Field(default=None, ge=0)
    page_number: int | None = Field(default=None, ge=1)
    source_pdf_path: str | None = None
    source_pdf_sha256: str | None = None
    image_sha256: str
    image_bytes_len: int = Field(ge=1)
    component_count: int = Field(ge=0)


class SchematicExtractionArtifact(BaseModel):
    """Self-contained extraction payload paired with run provenance."""

    provenance: ExtractionProvenance
    extraction: SchematicPageExtraction


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Stream a file in chunks and return its lowercase hex SHA-256 digest."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_json_atomic(payload: BaseModel | dict, output_path: Path) -> Path:
    """Atomically write JSON to disk via temp file + fsync + os.replace."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    content = (
        payload.model_dump_json(indent=2)
        if isinstance(payload, BaseModel)
        else json.dumps(payload, indent=2, ensure_ascii=False)
    )

    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return target


def render_pdf_page_to_png(
    pdf_path: Path,
    page_index: int = 0,
    dpi: int = 300,
    output_path: Path | None = None,
) -> bytes:
    """Render a single PDF page to PNG bytes using PyMuPDF

    and optionally save to disk.
    """
    resolved_pdf = Path(pdf_path)
    if not resolved_pdf.is_file():
        raise FileNotFoundError(f"Schematic PDF not found: {resolved_pdf}")

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    with pymupdf.open(resolved_pdf) as doc:
        if page_index < 0 or page_index >= len(doc):
            raise IndexError(
                f"page_index {page_index} out of range for PDF with {len(doc)} pages."
            )
        page = doc.load_page(page_index)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        png_bytes = pixmap.tobytes("png")

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)

    return png_bytes


def create_genai_client(settings: Settings) -> genai.Client:
    """Create a configured Google GenAI client from validated settings."""
    return genai.Client(api_key=settings.gemini_api_key.get_secret_value())


def extract_schematic_page(
    image_bytes: bytes,
    settings: Settings | None = None,
    client: genai.Client | None = None,
    mime_type: str = "image/png",
) -> SchematicPageExtraction:
    """Extract structured schematic data from image bytes

    using Gemini Structured Outputs.
    """
    cfg = settings or get_settings()
    genai_client = client or create_genai_client(cfg)

    response = genai_client.models.generate_content(
        model=cfg.gemini_model,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            "Extract the title block metadata, electrical components, and sheet notes.",
        ],
        config=types.GenerateContentConfig(
            system_instruction=EXTRACTION_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=SchematicPageExtraction,
            temperature=0.0,
        ),
    )

    if response.parsed is not None and isinstance(
        response.parsed, SchematicPageExtraction
    ):
        return response.parsed

    if not response.text:
        raise ValueError(
            "Gemini returned an empty response with no structured payload."
        )

    return SchematicPageExtraction.model_validate_json(response.text)


def save_extraction_artifacts(
    extraction: SchematicPageExtraction,
    image_bytes: bytes,
    settings: Settings,
    artifact_dir: Path,
    latency_ms: float,
    pdf_path: Path | None = None,
    page_index: int | None = None,
) -> tuple[Path, Path]:
    """Save extraction.json (envelope) and provenance.json

    atomically in artifact_dir.
    """
    resolved_pdf = Path(pdf_path) if pdf_path is not None else None
    provenance = ExtractionProvenance(
        extracted_at_utc=datetime.now(UTC).isoformat(),
        latency_ms=round(latency_ms, 2),
        model_id=settings.gemini_model,
        temperature=0.0,
        render_dpi=settings.render_dpi if resolved_pdf is not None else None,
        page_index=page_index,
        page_number=(page_index + 1) if page_index is not None else None,
        source_pdf_path=str(resolved_pdf) if resolved_pdf is not None else None,
        source_pdf_sha256=(
            sha256_file(resolved_pdf)
            if resolved_pdf is not None and resolved_pdf.is_file()
            else None
        ),
        image_sha256=sha256_bytes(image_bytes),
        image_bytes_len=len(image_bytes),
        component_count=len(extraction.components),
    )

    envelope = SchematicExtractionArtifact(
        provenance=provenance,
        extraction=extraction,
    )

    extraction_path = save_json_atomic(envelope, artifact_dir / "extraction.json")
    provenance_path = save_json_atomic(provenance, artifact_dir / "provenance.json")
    return extraction_path, provenance_path


def parse_schematic_pdf_page(
    pdf_path: Path,
    page_index: int = 0,
    settings: Settings | None = None,
    save_rendered_png: bool = True,
    save_json: bool = True,
) -> SchematicPageExtraction:
    """Render a PDF page, run structured VLM extraction,

    and optionally persist artifacts.
    """
    cfg = settings or get_settings()
    resolved_pdf = Path(pdf_path)
    artifact_dir = (
        cfg.data_processed_dir
        / "artifacts"
        / resolved_pdf.stem
        / f"page_{page_index + 1:04d}"
    )

    png_output_path: Path | None = (
        artifact_dir / "rendered.png" if save_rendered_png else None
    )

    png_bytes = render_pdf_page_to_png(
        pdf_path=resolved_pdf,
        page_index=page_index,
        dpi=cfg.render_dpi,
        output_path=png_output_path,
    )

    start = time.perf_counter()
    extraction = extract_schematic_page(image_bytes=png_bytes, settings=cfg)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if save_json:
        save_extraction_artifacts(
            extraction=extraction,
            image_bytes=png_bytes,
            settings=cfg,
            artifact_dir=artifact_dir,
            latency_ms=elapsed_ms,
            pdf_path=resolved_pdf,
            page_index=page_index,
        )

    return extraction
