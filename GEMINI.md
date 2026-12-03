# Schematic Copilot - Development Guidelines

## Commands (`uv run`)
- **Run Tests:** `uv run pytest`
- **Lint & Check:** `uv run ruff check .`

## Architecture
- **PDF Rendering (`pymupdf`):** Renders vector schematic PDF pages into high-DPI PNG pixmaps (`render_pdf_page_to_png`) with configurable DPI and deterministic output.
- **VLM Extraction (`google-genai`):** Uses Google GenAI SDK (`genai.Client`) with structured outputs (`response_schema`, `response_mime_type="application/json"`) and system instructions to parse title blocks, components, and notes.

## Pydantic Schema Rules
- Use Pydantic v2 (`BaseModel`, `Field`) for all data structures, artifacts, and validation contracts.
- Enforce strict typing, validation constraints (e.g., `ge=0`), and explicit default factories (`default_factory=list`).
- Ensure robust serialization and deserialization via `.model_dump_json()` and `.model_validate_json()`.

## Testing & Operational Constraints
- **No Live API Calls:** Tests must **never** make live Gemini API calls. Always mock `genai.Client` and responses (`MagicMock`).
- **Directory Scope:** Do **not** scan large raw image or PDF directories. Use isolated temporary directories (`tmp_path`) or explicitly targeted file paths.
