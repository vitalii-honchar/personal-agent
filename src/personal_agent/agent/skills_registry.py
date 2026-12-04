import asyncio
import logging
import os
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
    root_dir: Path
    skills_catalogue: list[SkillSpec] = field(default_factory=list)
    skills: dict[str, Skill] = field(default_factory=dict)

    async def reload(self) -> None:
        skills = await self._load_skills()
        self.skills_catalogue = [skill.spec for skill in skills]
        self.skills = {skill.spec.name: skill for skill in skills}

    async def _load_skills(self) -> list[Skill]:
        def log_walk_error(error: OSError) -> None:
            logger.error("Unable to scan skills under %s: %s", self.root_dir, error)

        def walk() -> list[Skill]:
            skills = []
            for directory, _, filenames in os.walk(
                self.root_dir, onerror=log_walk_error
            ):
                if SKILL_FILENAME not in filenames:
                    continue
                skill = self._load_skill(Path(directory).absolute() / SKILL_FILENAME)
                if skill is not None:
                    skills.append(skill)

            return skills

        return await asyncio.to_thread(walk)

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
