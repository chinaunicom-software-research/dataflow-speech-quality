"""Verify that importing this extension registers its operators and prompts.

Mirrors the scaffold's own test: the DataFlow registries must both gain entries,
which is what makes `import dataflow_speech_quality` enough to use the operators.
"""

import importlib
import sys

import pytest

from dataflow.utils.registry import OPERATOR_REGISTRY, PROMPT_REGISTRY

PKG_NAME = "dataflow_speech_quality"

EXPECTED_OPERATORS = {
    "HighQualitySpeechFilter",
    "SpeechTranscriptCleaner",
    "SpeechScriptEnhancer",
}
EXPECTED_PROMPTS = {
    "SpeechCleaningPrompt",
    "SpeechTopicSplitPrompt",
    "SpeechSectionSummaryPrompt",
}


@pytest.mark.cpu
def test_operators_and_prompts_are_registered():
    op_before = set(OPERATOR_REGISTRY._obj_map.keys())
    pr_before = set(PROMPT_REGISTRY._obj_map.keys())

    if PKG_NAME not in sys.modules:
        importlib.import_module(PKG_NAME)

    op_after = set(OPERATOR_REGISTRY._obj_map.keys())
    pr_after = set(PROMPT_REGISTRY._obj_map.keys())

    assert EXPECTED_OPERATORS <= op_after, (
        f"Missing operators: {sorted(EXPECTED_OPERATORS - op_after)}"
    )
    assert EXPECTED_PROMPTS <= pr_after, (
        f"Missing prompts: {sorted(EXPECTED_PROMPTS - pr_after)}"
    )

    print(f"[Delta] operators added: {sorted(op_after - op_before)}")
    print(f"[Delta] prompts added:   {sorted(pr_after - pr_before)}")


@pytest.mark.cpu
def test_operators_expose_bilingual_desc():
    """Every operator must describe itself in both languages for the docs/WebUI."""
    importlib.import_module(PKG_NAME)
    for name in sorted(EXPECTED_OPERATORS):
        op_cls = OPERATOR_REGISTRY.get(name)
        for lang in ("zh", "en"):
            desc = op_cls.get_desc(lang)
            assert isinstance(desc, str) and desc.strip(), f"{name}.get_desc({lang}) is empty"
