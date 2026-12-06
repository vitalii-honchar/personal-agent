import asyncio

import pytest

from personal_agent.agent.skills_registry import SkillsRegistry


async def test_default_directories_load_skills_with_project_precedence(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    project = tmp_path / "project"
    global_dir = home / ".agents" / "skills"
    project_dir = project / ".agents" / "skills"
    global_dir.mkdir(parents=True)
    project_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)

    (global_dir / "SKILL.md").write_text(
        "---\nname: research\ndescription: Global research\n---\n", encoding="utf-8"
    )
    global_skill = global_dir / "writing"
    global_skill.mkdir()
    (global_skill / "SKILL.md").write_text(
        "---\nname: writing\ndescription: Global writing\n---\n", encoding="utf-8"
    )
    (project_dir / "SKILL.md").write_text(
        "---\nname: research\ndescription: Project research\n---\n", encoding="utf-8"
    )

    registry = SkillsRegistry()
    await registry.reload()

    assert [(skill.name, skill.description) for skill in registry.skills_catalogue] == [
        ("research", "Project research"),
        ("writing", "Global writing"),
    ]
    assert registry.skills["research"].spec.location == project_dir / "SKILL.md"


async def test_registry_loads_symlinked_skills_and_skips_directory_cycles(tmp_path):
    registry_dir = tmp_path / "skills"
    registry_dir.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    (target / "SKILL.md").write_text(
        "---\nname: research\ndescription: Find sources\n---\n", encoding="utf-8"
    )
    (registry_dir / "linked").symlink_to(target, target_is_directory=True)
    (target / "cycle").symlink_to(registry_dir, target_is_directory=True)

    registry = SkillsRegistry(skills_dirs=[registry_dir])
    async with asyncio.timeout(2):
        await registry.reload()

    (skill,) = registry.skills_catalogue
    assert skill.name == "research"
    assert skill.location == registry_dir / "linked" / "SKILL.md"


async def test_reload_reflects_edits_and_removals(tmp_path):
    directory = tmp_path / "nested"
    directory.mkdir()
    path = directory / "SKILL.md"
    path.write_text(
        "\ufeff---\nname: research\ndescription: Find sources\n---\nRead sources.\n",
        encoding="utf-8",
    )
    registry = SkillsRegistry([tmp_path])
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
    registry = SkillsRegistry([tmp_path])

    await registry.reload()

    assert registry.skills_catalogue == []
    assert message in caplog.text
