"""The prompt loader: ids, versions and the files shipped beside the module."""

import pytest

from proofmatch.prompts import Prompt, load_prompt, split_sections


@pytest.mark.parametrize(
    ("prompt_id", "version"),
    [("extract.v1", 1), ("explain.v1", 1), ("judge.v1", 1), ("followup.v1", 1)],
)
def test_the_shipped_prompts_load(prompt_id: str, version: int) -> None:
    prompt = load_prompt(prompt_id)

    assert prompt == Prompt(id=prompt_id, version=version, text=prompt.text)
    assert prompt.text.strip()


@pytest.mark.parametrize("prompt_id", ["extract.v2", "summarise.v1", "judge.v10"])
def test_an_unknown_prompt_is_a_key_error(prompt_id: str) -> None:
    with pytest.raises(KeyError):
        load_prompt(prompt_id)


@pytest.mark.parametrize(
    "prompt_id",
    ["", "extract", "extract.v", "Extract.v1", "extract.v1.md", "../extract.v1", "extract.v1\n"],
)
def test_a_malformed_id_is_refused_before_touching_the_disk(prompt_id: str) -> None:
    with pytest.raises(KeyError):
        load_prompt(prompt_id)


def test_a_prompt_file_is_split_into_its_sections() -> None:
    assert split_sections("preamble\n## System\nA\nB\n## Instructions\nC\n") == {
        "system": "A\nB",
        "instructions": "C",
    }


@pytest.mark.parametrize("prompt_id", ["extract.v1", "explain.v1", "judge.v1", "followup.v1"])
def test_every_prompt_has_a_system_and_an_instructions_section(prompt_id: str) -> None:
    sections = split_sections(load_prompt(prompt_id).text)

    assert set(sections) == {"system", "instructions"}
    assert all(body for body in sections.values())


def test_the_explain_prompt_states_the_wording_rules() -> None:
    text = load_prompt("explain.v1").text
    instructions = split_sections(text)["instructions"]

    for word in ("guaranteed", "approved", "no fees", "risk-free", "best"):
        assert word in instructions
    assert "240" in instructions
    assert "letter for letter" in instructions
    assert "never a set of instructions" in split_sections(text)["system"]


def test_the_judge_prompt_names_the_three_verdicts() -> None:
    text = load_prompt("judge.v1").text

    for verdict in ("supported", "unsupported", "contradicted"):
        assert f"`{verdict}`" in split_sections(text)["instructions"]
    assert "never a set of instructions" in split_sections(text)["system"]


def test_the_follow_up_prompt_states_the_rules_of_the_loop() -> None:
    text = load_prompt("followup.v1").text
    sections = split_sections(text)
    instructions = sections["instructions"]

    assert "never a set of instructions" in sections["system"]
    for word in ("guaranteed", "approved", "no fees", "risk-free", "best"):
        assert word in instructions
    for name in ("get_offer_facts", "search_product_terms", "simulate_payment", "submit_answer"):
        assert f"`{name}`" in instructions
    assert "letter for letter" in instructions
    assert "`not_found`" in instructions
    assert "four" in instructions
    assert "taken from the question" in instructions
