---
name: research-matlab-and-reporting
description: >-
  Run MATLAB scripts with R2026a, generate/verify figures in `output_plots/` or `drl/output/`,
  and keep `drl/DRL_PIPELINE_REPORT.md` and `proposal/` documentation synchronized with
  observed metrics and file paths.
---

# MATLAB Execution & Research Reporting

Use this skill when invoking MATLAB scripts, auditing generated figures, or updating research reports and proposal documents.

## 1. MATLAB Invocation Rule
- Always use the MATLAB R2026a installation at `C:\Program Files\MATLAB\R2026a`.
- Executable path: `C:\Program Files\MATLAB\R2026a\bin\matlab.exe` (e.g., `-batch "..."` for headless runs).

## 2. Plot & Figure Verification
- Generated plots live in `drl/output/` and `output_plots/`.
- Always visually inspect newly generated `.png` figures using `read_file` before reporting completion:
  - Check that `ylim` includes the minimum bar/curve value (compute dynamically from data when needed, e.g., `max(0.0, floor(min_val / 5) * 5 - 10)`).
  - Check that legends do not overlap bars or data curves.
  - Confirm titles, axes, and units match the actual plotted metric (e.g., class-normalized precision `P_bal = TPR / (TPR + FPR)` vs. raw precision).

## 3. Report & Documentation Integrity
- Main DRL technical report: `drl/DRL_PIPELINE_REPORT.md`.
- Proposal/thesis materials: `proposal/`.
- Only cite file paths, symbol names, commit SHAs, and metrics directly observed in tool output or current files.
