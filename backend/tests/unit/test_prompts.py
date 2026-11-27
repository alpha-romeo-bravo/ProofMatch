"""The prompt loader: ids, versions and the files shipped beside the module."""

import pytest

from proofmatch.prompts import Prompt, load_prompt


@pytest.mark.parametrize(
    ("prompt_id", "version"),
    [("extract.v1", 1), ("explain.v1", 1), ("judge.v1", 1)],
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
