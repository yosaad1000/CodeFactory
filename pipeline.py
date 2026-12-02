"""Simple agentic pipeline to generate a Harbor 0.25.x task package from a source file.

Uses NVIDIA Nemotron 3 Ultra (`nvidia/nemotron-3-ultra-550b-a55b`) via OpenRouter.
Zero external dependencies (uses Python standard library only).
"""

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"


def load_env(env_path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ if not already set."""
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def call_nemotron(
    messages: list[dict[str, str]],
    api_key: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
) -> str:
    """Call Nemotron 3 Ultra via OpenRouter's chat completions API."""
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 8192,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        OPENROUTER_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/innodata-hackathon",
            "X-Title": "Harbor Task Generator",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter API error {e.code}: {body}") from e


def extract_files(text: str) -> dict[str, str]:
    """Extract files from <file path="...">...</file> blocks (or JSON fallback)."""
    pattern = re.compile(r'<file\s+path=["\']([^"\']+)["\']>\s*(.*?)\s*</file>', re.DOTALL)
    matches = pattern.findall(text)
    if matches:
        return {path.strip(): content for path, content in matches}

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = fence_match.group(1) if fence_match else text.strip()
    return json.loads(raw, strict=False)


def agent_step_plan(source_code: str, filename: str, api_key: str, model: str) -> str:
    """Agent Step 1: Analyze the code and propose a realistic feature-development task."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior software engineer designing realistic feature-development "
                "benchmark tasks for AI coding agents."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Analyze the following file `{filename}` and propose ONE realistic, "
                "well-scoped feature to add to it. Describe:\n"
                "1. The feature requirements and edge cases.\n"
                "2. How existing functionality must remain intact (regression checks).\n\n"
                f"```{Path(filename).suffix.lstrip('.') or 'text'}\n{source_code}\n```"
            ),
        },
    ]
    return call_nemotron(messages, api_key=api_key, model=model)


def agent_step_generate_package(
    source_code: str,
    filename: str,
    feature_plan: str,
    task_name: str,
    api_key: str,
    model: str,
) -> dict[str, str]:
    """Agent Step 2: Generate all Harbor 0.25.x task package files as JSON."""
    messages = [
        {
            "role": "system",
            "content": (
                "You generate Harbor 0.25.x compatible task packages. "
                'Output each file wrapped in <file path="relative/path">...</file> tags. '
                "Required files:\n"
                '- "instruction.md": Clear task prompt for the coding agent.\n'
                '- "task.toml": Valid Harbor 0.25.x+ TOML with ONLY valid fields:\n'
                '  version = "1.0"\n'
                '  [metadata] (author_name, difficulty, category, tags)\n'
                '  [verifier] with timeout_sec = 300.0 and environment_mode = "separate" (do NOT use entrypoint or timeout)\n'
                '  [agent] with timeout_sec = 600.0 (do NOT use max_turns or model)\n'
                '  [environment] with build_timeout_sec = 600.0, cpus = 1, memory_mb = 2048, storage_mb = 4096 (do NOT use copy, image, or packages)\n'
                '- "environment/Dockerfile": Dockerfile setting up the workspace with ONLY the original source file. '
                'Do NOT copy tests/, solution/, solve.sh, or test.sh into the image. Pin any pip packages to exact versions (e.g., pytest==8.3.4).\n'
                '- "solution/solve.sh": Bash script applying the reference implementation.\n'
                '- "tests/test.sh": Bash script running tests and writing "1" (pass) or "0" (fail) to /logs/verifier/reward.txt.\n'
                '- "tests/test_feature.py": Pytest/unittest suite testing both the new feature and existing behavior.'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task name: `{task_name}`\n"
                f"Source file: `{filename}`\n\n"
                f"Original code:\n```\n{source_code}\n```\n\n"
                f"Feature plan:\n{feature_plan}\n\n"
                "Generate the complete Harbor 0.25.x task package using <file path=\"...\">...</file> tags."
            ),
        },
    ]
    raw = call_nemotron(messages, api_key=api_key, model=model)
    return extract_files(raw)


def validate_package(output_dir: Path) -> list[str]:
    """Validate that the generated directory conforms to Harbor 0.25.x structure."""
    required_files = [
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
        "solution/solve.sh",
        "tests/test.sh",
    ]
    errors = []
    for rel in required_files:
        if not (output_dir / rel).is_file():
            errors.append(f"Missing required file: {rel}")

    test_sh = output_dir / "tests/test.sh"
    if test_sh.is_file():
        content = test_sh.read_text(encoding="utf-8")
        if "/logs/verifier/reward.txt" not in content and "/logs/verifier/reward.json" not in content:
            errors.append("tests/test.sh does not write to /logs/verifier/reward.txt or reward.json")

    return errors


def write_package(files: dict[str, str], output_dir: Path, source_file: Path) -> None:
    """Write generated files and copy the original source file into environment/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in files.items():
        target = output_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    env_src = output_dir / "environment" / source_file.name
    env_src.parent.mkdir(parents=True, exist_ok=True)
    env_src.write_text(source_file.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a Harbor 0.25.x task package from a source code file using Nemotron 3 Ultra."
    )
    parser.add_argument("source_file", type=Path, help="Path to the input source code file")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for the Harbor task package (default: ./tasks/<filename>)",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenRouter model ID (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    load_env(Path(".env"))
    api_key = os.environ.get("OPEN_ROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("Error: OPEN_ROUTER_API_KEY not found in .env or environment.")

    if not args.source_file.is_file():
        raise SystemExit(f"Error: Source file not found: {args.source_file}")

    task_name = args.source_file.stem.replace("_", "-").lower()
    output_dir = args.output_dir or Path("tasks") / task_name
    source_code = args.source_file.read_text(encoding="utf-8")

    print(f"[1/3] Analyzing {args.source_file} with {args.model}...")
    feature_plan = agent_step_plan(source_code, args.source_file.name, api_key, args.model)

    print(f"[2/3] Generating Harbor 0.25.x package in {output_dir}...")
    files = agent_step_generate_package(
        source_code, args.source_file.name, feature_plan, task_name, api_key, args.model
    )
    write_package(files, output_dir, args.source_file)

    print("[3/3] Validating Harbor 0.25.x package...")
    errors = validate_package(output_dir)
    if errors:
        print("Validation warnings:")
        for err in errors:
            print(f"  - {err}")
    else:
        print(f"Success! Harbor 0.25.x task package created at: {output_dir}")


if __name__ == "__main__":
    main()
