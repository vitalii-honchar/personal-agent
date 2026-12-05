# Personal Agent

For development work, read [the project development skill](.agents/skills/personal-agent-development/SKILL.md).

Before each commit, run `make code-style` from the repository root. Fix all issues reported by Pylance, Pyright, and Ruff, then rerun the checks and commit only after they pass. Pyright runs the command-line type check using the shared Pylance configuration in `pyproject.toml`.

Before marking a task complete, commit every file you added or edited for that task and push those commits to the remote repository.
