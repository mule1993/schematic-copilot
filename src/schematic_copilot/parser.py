from pathlib import Path

import pymupdf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from schematic_copilot.config import Settings, get_settings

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
        description="Component class such as breaker, motor, terminal, relay, or sensor.",
    )
    description: str | None = Field(
        default=None,
        description="Component label, current rating, cable spec, or functional note if shown.",
    )
    terminals: list[str] = Field(
        default_factory=list,
        description="Visible pin, terminal, or wire identifiers associated with the component.",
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


def render_pdf_page_to_png(
    pdf_path: Path,
    page_index: int = 0,
    dpi: int = 300,
    output_path: Path | None = None,
) -> bytes:
    """Render a single PDF page to PNG bytes using PyMuPDF and optionally save to disk."""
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
    """Extract structured schematic data from image bytes using Gemini Structured Outputs."""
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


def parse_schematic_pdf_page(
    pdf_path: Path,
    page_index: int = 0,
    settings: Settings | None = None,
    save_rendered_png: bool = True,
) -> SchematicPageExtraction:
    """Render a PDF page at configured DPI and run structured VLM extraction."""
    cfg = settings or get_settings()
    png_output_path: Path | None = None
    if save_rendered_png:
        stem = Path(pdf_path).stem
        png_output_path = cfg.data_processed_dir / f"{stem}_p{page_index + 1}.png"

    png_bytes = render_pdf_page_to_png(
        pdf_path=pdf_path,
        page_index=page_index,
        dpi=cfg.render_dpi,
        output_path=png_output_path,
    )
    return extract_schematic_page(image_bytes=png_bytes, settings=cfg)


if __name__ == "__main__":
    # Example usage for testing
    settings = get_settings()
    pdf_file = Path("data/raw/sample.pdf")
    page_number = 0  # First page
    extraction_result = parse_schematic_pdf_page(
        pdf_path=pdf_file,
        page_index=page_number,
        settings=settings,
        save_rendered_png=True,
    )
    print(extraction_result.model_dump_json(indent=2))
