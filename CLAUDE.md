# Helios

From-scratch Rust LLM inference engine, benchmarked against vLLM. Plan and milestones: `ROADMAP.md`. Specs: `specs/`.

Check: `./check.sh` (fmt, clippy -D warnings, tests). Prints `CHECK PASSED`. Works in WSL and Git Bash.

- Plain `cargo build` in Git Bash fails: coreutils `link` shadows MSVC `link.exe`. `check.sh` works around it; otherwise use PowerShell.
- `tools/` is Python test-only tooling (HF oracle), run with `venv/Scripts/python`. Never used by the server.
- Dev model: `models/qwen2.5-0.5b-instruct/` (gitignored).
