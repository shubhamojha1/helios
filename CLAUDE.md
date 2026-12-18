# Helios

From-scratch Rust LLM inference engine, benchmarked against vLLM. Plan and milestones: `ROADMAP.md`. Specs: `specs/`.

Check: `powershell -File check.ps1` (fmt, clippy -D warnings, tests). Prints `CHECK PASSED`.

- Build from PowerShell, not Git Bash: Git Bash's coreutils `link` shadows MSVC `link.exe`.
- `tools/` is Python test-only tooling (HF oracle), run with `venv/Scripts/python`. Never used by the server.
- Dev model: `models/qwen2.5-0.5b-instruct/` (gitignored).
