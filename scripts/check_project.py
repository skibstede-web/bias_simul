"""Run the project quality gate commands."""

import subprocess

COMMANDS = [
    ["uv", "run", "pytest"],
    ["uv", "run", "ruff", "check", "."],
    ["uv", "run", "mypy", "src"],
]


def main() -> int:
    for command in COMMANDS:
        print("\n=== " + " ".join(command) + " ===", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            return completed.returncode
    print("\nAll project checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
