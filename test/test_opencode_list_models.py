"""Tests for opencode-list-models.py model parser.

Run with: python -m pytest test/test_opencode_list_models.py -v
"""
import json
import sys
import os

# Add the project root to path so we can import the helper
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from opencode_list_models import parse_verbose_output, get_context_window


SAMPLE_VERBOSE_OUTPUT = """\
opencode/big-pickle
{
  "id": "big-pickle",
  "api": {
    "id": "big-pickle",
    "npm": "@ai-sdk/openai-compatible",
    "url": "https://opencode.ai/zen/v1"
  },
  "status": "active",
  "name": "Big Pickle",
  "providerID": "opencode",
  "capabilities": {
    "temperature": true,
    "reasoning": false,
    "toolcall": true,
    "input": {"text": true, "image": false},
    "output": {"text": true}
  },
  "limit": {
    "context": 200000,
    "output": 16000
  }
}
litellm/minimax-m3
{
  "id": "minimax-m3",
  "api": {
    "id": "minimax-m3",
    "npm": "@ai-sdk/openai-compatible"
  },
  "status": "active",
  "name": "MiniMax M3",
  "providerID": "litellm",
  "capabilities": {
    "toolcall": true,
    "reasoning": false,
    "input": {"text": true, "image": false}
  },
  "limit": {
    "context": 0,
    "output": 0
  }
}
litellm/gemma-4-31b
{
  "id": "gemma-4-31b",
  "api": {
    "id": "gemma-4-31b",
    "npm": "@ai-sdk/openai-compatible"
  },
  "status": "active",
  "name": "Gemma 4 31B",
  "providerID": "litellm",
  "capabilities": {
    "toolcall": true,
    "reasoning": false,
    "input": {"text": true, "image": true}
  },
  "limit": {
    "context": 128000,
    "output": 8096
  }
}
"""


class TestParseVerboseOutput:
    def test_parses_correct_number_of_models(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        assert len(models) == 3

    def test_model_name_is_providerid_slash_modelid(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        names = {m["model_name"] for m in models}
        assert "opencode/big-pickle" in names
        assert "litellm/minimax-m3" in names
        assert "litellm/gemma-4-31b" in names

    def test_display_name_from_metadata(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert by_name["opencode/big-pickle"]["display_name"] == "Big Pickle"
        assert by_name["litellm/minimax-m3"]["display_name"] == "MiniMax M3"

    def test_context_window_from_limit_field(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert by_name["opencode/big-pickle"]["context_window_tokens"] == 200_000
        assert by_name["litellm/gemma-4-31b"]["context_window_tokens"] == 128_000

    def test_context_window_fallback_for_zero(self):
        """When limit.context is 0, fall back to _KNOWN_WINDOWS or default."""
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        # minimax-m3 has context=0 → falls back to _KNOWN_WINDOWS["minimax-m3"] = 1_000_000
        assert by_name["litellm/minimax-m3"]["context_window_tokens"] == 1_000_000

    def test_tool_use_capability(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        for m in models:
            assert m["supports_tool_use"] is True  # all sample models support toolcall

    def test_vision_capability_from_image_input(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert by_name["opencode/big-pickle"]["supports_vision"] is False
        assert by_name["litellm/gemma-4-31b"]["supports_vision"] is True

    def test_required_fields_present(self):
        """Each entry must have all fields KiroCrew's api_models handler reads."""
        required = {"model_name", "display_name", "context_window_tokens",
                    "provider_id", "supports_tool_use", "supports_vision", "supports_reasoning"}
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        for m in models:
            missing = required - set(m.keys())
            assert not missing, f"Model {m.get('model_name')} missing fields: {missing}"

    def test_output_is_valid_json_shape(self):
        """The full output wraps models in {"models": [...]} dict."""
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        payload = json.dumps({"models": models})
        parsed = json.loads(payload)
        assert isinstance(parsed.get("models"), list)
        assert len(parsed["models"]) == 3

    def test_empty_output_returns_empty_list(self):
        assert parse_verbose_output("") == []

    def test_output_with_only_blank_lines_returns_empty_list(self):
        assert parse_verbose_output("\n\n\n") == []


class TestGetContextWindow:
    def test_known_model_with_zero_limit(self):
        assert get_context_window("minimax-m3", 0) == 1_000_000

    def test_known_model_with_nonzero_limit_uses_limit(self):
        assert get_context_window("minimax-m3", 50_000) == 50_000

    def test_unknown_model_with_zero_returns_default(self):
        assert get_context_window("some-unknown-model-xyz", 0) == 200_000

    def test_exact_known_values(self):
        assert get_context_window("gemma-4-31b", 0) == 128_000
        assert get_context_window("deepseek-v3", 0) == 128_000


class TestSafeField:
    """Tests for the safe field classification."""

    def test_litellm_models_are_safe(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert by_name["litellm/minimax-m3"]["safe"] is True
        assert by_name["litellm/gemma-4-31b"]["safe"] is True

    def test_opencode_free_models_are_not_safe(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert by_name["opencode/big-pickle"]["safe"] is False

    def test_safe_field_present_on_all_models(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        for m in models:
            assert "safe" in m, f"Model {m['model_name']} missing 'safe' field"
            assert isinstance(m["safe"], bool), f"safe must be bool, got {type(m['safe'])}"

    def test_safe_field_in_json_output(self):
        """The safe field must survive JSON serialization round-trip."""
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        payload = json.loads(json.dumps({"models": models}))
        for m in payload["models"]:
            assert "safe" in m
            assert isinstance(m["safe"], bool)



class TestCapabilityScoreField:
    """Tests for the capability_score field."""

    def test_score_field_present_on_all_models(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        for m in models:
            assert "capability_score" in m, f"Model {m['model_name']} missing 'capability_score'"
            score = m["capability_score"]
            assert isinstance(score, float), f"capability_score must be float, got {type(score)}"
            assert 0.0 <= score <= 1.0, f"score {score} out of range for {m['model_name']}"

    def test_minimax_m3_has_high_score(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert by_name["litellm/minimax-m3"]["capability_score"] >= 0.85

    def test_gemma_4_31b_has_low_score(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert by_name["litellm/gemma-4-31b"]["capability_score"] <= 0.40

    def test_big_pickle_is_strong(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert by_name["opencode/big-pickle"]["capability_score"] >= 0.70

    def test_score_ordering_minimax_stronger_than_gemma(self):
        """Sanity: minimax-m3 must score higher than gemma-4-31b."""
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        by_name = {m["model_name"]: m for m in models}
        assert (by_name["litellm/minimax-m3"]["capability_score"]
                > by_name["litellm/gemma-4-31b"]["capability_score"])

    def test_unknown_model_defaults_to_mid_range(self):
        """A model not in _MODEL_CAPABILITY_SCORE defaults to 0.50."""
        raw = """\
opencode/some-unknown-future-model
{
  "id": "some-unknown-future-model",
  "name": "Future Model",
  "providerID": "opencode",
  "capabilities": {"toolcall": true, "input": {"text": true, "image": false}},
  "limit": {"context": 128000, "output": 8000}
}
"""
        models = parse_verbose_output(raw)
        assert len(models) == 1
        assert models[0]["capability_score"] == 0.50

    def test_score_in_json_output(self):
        models = parse_verbose_output(SAMPLE_VERBOSE_OUTPUT)
        payload = json.loads(json.dumps({"models": models}))
        for m in payload["models"]:
            assert "capability_score" in m
            assert isinstance(m["capability_score"], float)
