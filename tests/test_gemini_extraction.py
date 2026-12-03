from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr, ValidationError

from schematic_copilot.config import Settings
from schematic_copilot.parser import (
    SchematicComponent,
    SchematicPageExtraction,
    extract_schematic_page,
)


@pytest.fixture
def test_settings() -> Settings:
    """Return isolated Settings pointing at dummy test values."""
    return Settings(
        gemini_api_key=SecretStr("dummy-api-key-for-testing"),
        gemini_model="gemini-3.5-flash-lite",
    )


def test_schema_fields_and_types() -> None:
    """Verify Pydantic schema model validation, types,

    and nested structures match expected values.
    """
    data = {
        "sheet_title": "Main Power Distribution",
        "drawing_number": "E-101",
        "components": [
            {
                "designator": "-F1",
                "category": "breaker",
                "description": "Main breaker 10A",
                "terminals": ["1", "2"],
            }
        ],
        "notes": ["Ensure proper grounding."],
    }
    extracted = SchematicPageExtraction.model_validate(data)
    assert extracted.sheet_title == "Main Power Distribution"
    assert extracted.drawing_number == "E-101"
    assert len(extracted.components) == 1
    comp = extracted.components[0]
    assert isinstance(comp, SchematicComponent)
    assert comp.designator == "-F1"
    assert comp.category == "breaker"
    assert comp.description == "Main breaker 10A"
    assert comp.terminals == ["1", "2"]
    assert extracted.notes == ["Ensure proper grounding."]


def test_schema_validation_failures() -> None:
    """Verify Pydantic schema rejects invalid data

    (missing required fields or invalid types).
    """
    invalid_data = {
        "components": [
            {
                "category": "breaker",
            }
        ]
    }
    with pytest.raises(ValidationError):
        SchematicPageExtraction.model_validate(invalid_data)


def test_extract_schematic_page_mock_success(
    test_settings: Settings,
) -> None:
    """Test successful extraction with mocked Google

    GenAI client returning structured object.
    """
    mock_client = MagicMock()
    expected_extraction = SchematicPageExtraction(
        sheet_title="Control Panel",
        drawing_number="DWG-001",
        components=[
            SchematicComponent(
                designator="-K1",
                category="relay",
                description="24VDC Control Relay",
                terminals=["A1", "A2", "11", "14"],
            )
        ],
        notes=["Check coil voltage."],
    )
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=expected_extraction,
        text=None,
    )

    image_bytes = b"\x89PNG\r\n\x1a\nfakepngdata"
    result = extract_schematic_page(
        image_bytes=image_bytes,
        settings=test_settings,
        client=mock_client,
    )

    assert result == expected_extraction
    mock_client.models.generate_content.assert_called_once()


def test_extract_schematic_page_json_text_fallback(
    test_settings: Settings,
) -> None:
    """Test extraction fallback when response.parsed is None

    but response.text contains valid JSON.
    """
    mock_client = MagicMock()
    json_payload = {
        "sheet_title": "IO Module",
        "drawing_number": "DWG-002",
        "components": [
            {
                "designator": "-B1",
                "category": "sensor",
                "description": "Proximity sensor",
                "terminals": ["BN", "BU", "BK"],
            }
        ],
        "notes": [],
    }
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text=str(json_payload).replace("'", '"'),
    )

    image_bytes = b"\x89PNG\r\n\x1a\nfakepngdata"
    result = extract_schematic_page(
        image_bytes=image_bytes,
        settings=test_settings,
        client=mock_client,
    )

    assert result.sheet_title == "IO Module"
    assert result.components[0].designator == "-B1"


def test_extract_schematic_page_malformed_json_error(
    test_settings: Settings,
) -> None:
    """Verify extraction handles malformed JSON text fallback

    or validation failures predictably.
    """
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text="not valid json payload",
    )

    image_bytes = b"\x89PNG\r\n\x1a\nfakepngdata"
    with pytest.raises((ValueError, ValidationError)):
        extract_schematic_page(
            image_bytes=image_bytes,
            settings=test_settings,
            client=mock_client,
        )


def test_network_isolation_guard(test_settings: Settings) -> None:
    """Guard assertion confirming no real network/API client call is invoked."""
    with patch("schematic_copilot.parser.genai.Client") as mock_genai_cls:
        mock_instance = MagicMock()
        mock_genai_cls.return_value = mock_instance

        mock_instance.models.generate_content.return_value = SimpleNamespace(
            parsed=SchematicPageExtraction(sheet_title="Isolated Sheet"),
            text=None,
        )

        result = extract_schematic_page(
            image_bytes=b"\x89PNG\r\n\x1a\n",
            settings=test_settings,
            client=None,
        )

        assert result.sheet_title == "Isolated Sheet"
        mock_genai_cls.assert_called_once_with(
            api_key="dummy-api-key-for-testing"
        )
        mock_instance.models.generate_content.assert_called_once()
