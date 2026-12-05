import pytest

from personal_agent.agent.skills_registry import SkillsRegistry


async def test_reload_reflects_edits_and_removals(tmp_path):
    directory = tmp_path / "nested"
    directory.mkdir()
    path = directory / "SKILL.md"
    path.write_text(
        "\ufeff---\nname: research\ndescription: Find sources\n---\nRead sources.\n",
        encoding="utf-8",
    )
    registry = SkillsRegistry(tmp_path)
    await registry.reload()

    (skill,) = registry.skills_catalogue
    assert (skill.name, skill.description, skill.location) == (
        "research",
        "Find sources",
        path,
    )
    assert registry.skills["research"].instructions == "Read sources.\n"

    path.write_text(
        "---\nname: summarize\ndescription: Summarize findings\n---\nWrite a summary.\n",
        encoding="utf-8",
    )
    await registry.reload()
    assert list(registry.skills) == ["summarize"]
    assert registry.skills["summarize"].instructions == "Write a summary.\n"

    path.unlink()
    await registry.reload()
    assert registry.skills_catalogue == []
    assert registry.skills == {}


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"no metadata", "missing opening"),
        (b"---\nname: research", "missing closing"),
        (b"---\nname: [\n---\n", "invalid YAML"),
        (b"---\n- research\n---\n", "must be a mapping"),
        (b"---\nname: research\ndescription: ' '\n---\n", "non-empty string"),
        (b"\xff", "Unable to read skill file"),
    ],
)
async def test_invalid_skills_are_skipped_with_a_diagnostic(
    tmp_path, caplog, contents, message
):
    (tmp_path / "SKILL.md").write_bytes(contents)
    registry = SkillsRegistry(tmp_path)

    await registry.reload()

    assert registry.skills_catalogue == []
    assert message in caplog.text
