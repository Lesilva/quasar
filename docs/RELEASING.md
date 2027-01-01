# Quasar Release Checklist & Notes Style Guide

Every tagged release (`vX.Y.Z`) must follow this checklist so GitHub Releases, READMEs, and deployment scripts stay accurate and user-ready.

## 1. Release Notes Style Guide
- **Write for users and operators, not internal dev logs.**
- **Do NOT include internal development grouping** (no `Wave 1 / Wave 2 / Wave 3`, no raw sequential patch numbers like `0074/0076/0077`, no internal scratch benchmarks or debug notes).
- Structure every release section in [`CHANGELOG.md`](../CHANGELOG.md) as:
  1. **Highlights**: 3–5 concise, impact-first bullet points explaining what improved and measured gains.
  2. **Performance Summary** *(when benchmarks changed)*: compact comparison table with hardware, model, and key metrics.
  3. **New Features & Improvements**: grouped cleanly by subsystem (*Speculative Decoding*, *Blackwell SM12x Kernels*, *OpenAI / Responses & Multimodal API*, *Memory & Stability*).
  4. **Upgrade & Prebuilt Artifacts**: GHCR image tag and zero-Docker installer command.

## 2. Pre-Tag File Checklist
Before running `git tag -a vX.Y.Z -m "Quasar vX.Y.Z"`:
1. **GitHub Issues & PRs triage**: Check open Issues (`gh issue list --state open`) and PRs (`gh pr list --state open`) to resolve or account for community bug reports and contributions before cutting the release.
2. **Version bump**: Update `quasar/__init__.py` (`__version__`) and `pyproject.toml` (`version`).
3. **Release notes**: Add a polished `## [vX.Y.Z] - YYYY-MM-DD` section at the top of `CHANGELOG.md`. The GitHub Release workflow (`.github/workflows/release.yml`) automatically extracts this section as the GitHub Release body.
4. **READMEs**: Update both `README.md` and `README.zh-CN.md`:
   - Current version badge/heading and benchmark summary tables (no stale `v0.19.x` numbers).
   - `Releases & Production Status` highlights and repo layout counts (if changed).
5. **Docs**: Update `docs/BENCHMARKS.md` (latest verified scorecards) and `docs/ROADMAP.md` (mark released milestone).
6. **Tests**: Run `python3 tests/test_quasar_repo.py` and confirm all sequential SGLang patches pass cleanly.

## 3. Post-Tag Verification
- Confirm both **Quasar CI** and **Quasar Release** GitHub Actions workflows finish green.
- Verify the GitHub Release page (`gh release view vX.Y.Z`) displays the curated `CHANGELOG.md` notes plus all 4 dual-arch `qfuse_ext-*.so` / `.sha256` assets.
