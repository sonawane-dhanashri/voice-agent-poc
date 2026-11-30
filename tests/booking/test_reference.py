from __future__ import annotations

import pytest

from voice_agent.booking.reference import matches_pattern, normalize_name, normalize_reference


@pytest.mark.parametrize(
    "spoken",
    ["SK-48213", "sk48213", "S K 4 8 2 1 3", " sk - 48213 ", "SK.48213", "ＳＫ４８２１３"],
)
def test_reference_variants_normalise_to_one_form(spoken: str) -> None:
    assert normalize_reference(spoken) == "SK48213"


def test_reference_pattern_is_a_full_match() -> None:
    pattern = "^SK[0-9]{5}$"
    assert matches_pattern("SK48213", pattern)
    assert not matches_pattern("SK482130", pattern)
    assert not matches_pattern("BW48213", pattern)


@pytest.mark.parametrize("variant", ["sharma", " SHARMA ", "Sharma", "Shármá"])
def test_names_compare_ignoring_case_spacing_and_accents(variant: str) -> None:
    assert normalize_name(variant) == normalize_name("Sharma")
