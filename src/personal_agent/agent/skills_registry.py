import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

SKILL_FILENAME = "SKILL.md"


@dataclass
class SkillSpec:
    name: str
    description: str
    location: Path


@dataclass
class Skill:
    spec: SkillSpec
    instructions: str


@dataclass
class SkillsRegistry:
    skills_dirs: list[Path] = field(
        default_factory=lambda: [Path("~/.agents/skills"), Path(".agents/skills")]
    )
    skills_catalogue: list[SkillSpec] = field(default_factory=list)
    skills: dict[str, Skill] = field(default_factory=dict)

    async def reload(self) -> None:
        skills = await asyncio.to_thread(self._load_skills)
        self.skills_catalogue = [skills[name].spec for name in sorted(skills)]
        self.skills = skills

    def _load_skills(self) -> dict[str, Skill]:
        def log_walk_error(error: OSError) -> None:
            if not isinstance(error, FileNotFoundError):
                logger.error("Unable to scan skills: %s", error)

        skills: dict[str, Skill] = {}
        for skills_dir in self.skills_dirs:
            root = skills_dir.expanduser().absolute()
            visited: set[Path] = set()
            for directory, subdirectories, filenames in root.walk(
                on_error=log_walk_error, follow_symlinks=True
            ):
                target = directory.resolve()
                if target in visited:
                    subdirectories.clear()
                    continue
                visited.add(target)
                subdirectories.sort()
                if SKILL_FILENAME not in filenames:
                    continue
                skill = self._load_skill(directory / SKILL_FILENAME)
                if skill is not None:
                    skills[skill.spec.name] = skill

        return skills

    def _load_skill(self, path: Path) -> Skill | None:
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
        except (OSError, UnicodeDecodeError) as error:
            logger.error("Unable to read skill file %s: %s", path, error)
            return None

        if not lines or lines[0].rstrip() != "---":
            logger.error("%s: missing opening YAML frontmatter delimiter (---)", path)
            return None

        for end in range(1, len(lines)):
            if lines[end].rstrip() == "---":
                break
        else:
            logger.error("%s: missing closing YAML frontmatter delimiter (---)", path)
            return None

        try:
            metadata = yaml.safe_load("".join(lines[1:end]))
        except (yaml.YAMLError, ValueError, OverflowError, RecursionError) as error:
            logger.error("%s: invalid YAML frontmatter: %s", path, error)
            return None

        if not isinstance(metadata, dict):
            logger.error("%s: YAML frontmatter must be a mapping", path)
            return None

        for key in ("name", "description"):
            value = metadata.get(key)
            if not isinstance(value, str) or not value.strip():
                logger.error(
                    "%s: frontmatter field '%s' must be a non-empty string", path, key
                )
                return None

        return Skill(
            spec=SkillSpec(
                name=metadata["name"],
                description=metadata["description"],
                location=path,
            ),
            instructions="".join(lines[end + 1 :]),
        )
