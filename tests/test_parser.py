from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pymupdf
import pytest
from pydantic import SecretStr

from schematic_copilot.config import Settings
from schematic_copilot.parser import (
    ExtractionProvenance,
    SchematicComponent,
    SchematicExtractionArtifact,
    SchematicPageExtraction,
    extract_schematic_page,
    render_pdf_page_to_png,
    save_extraction_artifacts,
    save_json_atomic,
)


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Create a 2-page synthetic PDF in tmp_path for deterministic rendering tests."""
    pdf_path = tmp_path / "line_schematic.pdf"
    doc = pymupdf.open()

    page0 = doc.new_page(width=595, height=842)
    page0.insert_text((72, 100), "Motor Feeder -M121 | Breaker -F121")

    page1 = doc.new_page(width=595, height=842)
    page1.insert_text((72, 100), "Terminal Strip -X40 | Cable =.3102-W121")

    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings pointing at temporary directories."""
    return Settings(
        gemini_api_key=SecretStr("test-api-key-not-real"),
        gemini_model="gemini-3.5-flash-lite",
        render_dpi=150,
        data_raw_dir=tmp_path / "raw",
        data_processed_dir=tmp_path / "processed",
    )


@pytest.fixture
def sample_extraction() -> SchematicPageExtraction:
    """Return a realistic structured schematic extraction model."""
    return SchematicPageExtraction(
        sheet_title="Preform Cooling Fans - Module 2",
        drawing_number="DWG-3102-01",
        components=[
            SchematicComponent(
                designator="-F121",
                category="breaker",
                description="1,1-1,6A circuit breaker",
                terminals=["1", "2", "3", "4", "5", "6", "95", "96", "97", "98"],
            ),
            SchematicComponent(
                designator="-M121",
                category="motor",
                description=(
                    "Preform cooling fan 1, "
                    "cable =.3102-W121 JZ-603-CY 4x2.5 mm²"
                ),
                terminals=["PE", "SH", "1", "2", "3"],
            ),
        ],
        notes=["Refer to sheet /10.1 and /90.1"],
    )


def test_render_pdf_page_to_png_returns_bytes_and_writes_file(
    sample_pdf: Path,
    tmp_path: Path,
) -> None:
    out_png = tmp_path / "out" / "page_0001.png"
    png_bytes = render_pdf_page_to_png(
        pdf_path=sample_pdf,
        page_index=0,
        dpi=150,
        output_path=out_png,
    )

    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert out_png.is_file()
    assert out_png.read_bytes() == png_bytes


def test_render_pdf_page_to_png_invalid_inputs(
    sample_pdf: Path, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        render_pdf_page_to_png(tmp_path / "missing.pdf", page_index=0)

    with pytest.raises(IndexError):
        render_pdf_page_to_png(sample_pdf, page_index=5)

    with pytest.raises(IndexError):
        render_pdf_page_to_png(sample_pdf, page_index=-1)


def test_save_json_atomic_writes_valid_json_and_leaves_no_tmp_files(
    sample_extraction: SchematicPageExtraction,
    tmp_path: Path,
) -> None:
    target = tmp_path / "nested" / "extraction.json"
    saved = save_json_atomic(sample_extraction, target)

    assert saved == target
    assert target.is_file()

    reloaded = SchematicPageExtraction.model_validate_json(
        target.read_text(encoding="utf-8")
    )
    assert reloaded == sample_extraction

    leftover_temps = list(target.parent.glob("*.tmp"))
    assert leftover_temps == []


def test_save_json_atomic_cleans_up_temp_file_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "broken.json"

    def boom(_: object, *args: object, **kwargs: object) -> None:
        raise OSError("Simulated atomic swap failure")

    monkeypatch.setattr("os.replace", boom)

    with pytest.raises(OSError, match="Simulated atomic swap failure"):
        save_json_atomic({"ok": True}, target)

    assert not target.exists()
    assert list(target.parent.glob(".*.tmp")) == []


def test_save_extraction_artifacts_creates_envelope_and_provenance(
    sample_pdf: Path,
    sample_extraction: SchematicPageExtraction,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    png_bytes = render_pdf_page_to_png(sample_pdf, page_index=1, dpi=150)
    artifact_dir = tmp_path / "artifacts" / "line_schematic" / "page_0002"

    ext_path, prov_path = save_extraction_artifacts(
        extraction=sample_extraction,
        image_bytes=png_bytes,
        settings=test_settings,
        artifact_dir=artifact_dir,
        latency_ms=425.678,
        pdf_path=sample_pdf,
        page_index=1,
    )

    assert ext_path.is_file()
    assert prov_path.is_file()

    envelope = SchematicExtractionArtifact.model_validate_json(
        ext_path.read_text(encoding="utf-8")
    )
    provenance = ExtractionProvenance.model_validate_json(
        prov_path.read_text(encoding="utf-8")
    )

    assert envelope.extraction == sample_extraction
    assert envelope.provenance == provenance
    assert provenance.model_id == "gemini-3.5-flash-lite"
    assert provenance.page_index == 1
    assert provenance.page_number == 2
    assert provenance.render_dpi == 150
    assert provenance.component_count == 2
    assert provenance.image_bytes_len == len(png_bytes)
    assert provenance.source_pdf_sha256 is not None
    assert len(provenance.source_pdf_sha256) == 64
    assert len(provenance.image_sha256) == 64


def test_extract_schematic_page_uses_parsed_response_when_available(
    sample_extraction: SchematicPageExtraction,
    test_settings: Settings,
) -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=sample_extraction,
        text=None,
    )

    result = extract_schematic_page(
        image_bytes=b"\x89PNG\r\n\x1a\nfakedata",
        settings=test_settings,
        client=mock_client,
    )

    assert result == sample_extraction
    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert call_kwargs["config"].response_schema is SchematicPageExtraction
    assert call_kwargs["config"].response_mime_type == "application/json"


def test_extract_schematic_page_falls_back_to_json_text(
    sample_extraction: SchematicPageExtraction,
    test_settings: Settings,
) -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text=sample_extraction.model_dump_json(),
    )

    result = extract_schematic_page(
        image_bytes=b"\x89PNG\r\n\x1a\nfakedata",
        settings=test_settings,
        client=mock_client,
    )

    assert result == sample_extraction


def test_extract_schematic_page_raises_on_empty_response(
    test_settings: Settings,
) -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text="",
    )

    with pytest.raises(ValueError, match="empty response"):
        extract_schematic_page(
            image_bytes=b"\x89PNG\r\n\x1a\nfakedata",
            settings=test_settings,
            client=mock_client,
        )
