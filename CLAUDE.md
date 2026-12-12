CLAUDE.md — ALCE
Project Context
ALCE (Auto-Label Correction Estimator) is a computer vision research project for AI-assisted annotation using BDD100K and CVAT.
- Read docs/PLAN_V5.md for the current research design and approved architecture (V5, object-centric).
- The progress table at the top of docs/PLAN_V5.md gives the current phase and implementation status.
- Use the repository, configuration files and verified artifacts as evidence of implementation state. Report inconsistencies instead of guessing.
- Historical plans and implementations are references, not current requirements.
- Do not change research objectives, approved architecture, dataset splits or evaluation protocols without user approval.
Working Principles
- Inspect existing code and artifacts before implementing. Reuse working components; avoid unnecessary rewrites, abstractions and dependencies.
- Work within the approved phase. Do not automatically advance to the next phase or launch expensive jobs.
- For major changes, propose a plan and explain trade-offs before implementation. In Plan Mode, do not modify project files or launch jobs.
- Never fabricate data, metrics, experiment results or execution status. Distinguish implemented, tested, evaluated and blocked.
- Preserve existing datasets, checkpoints, prediction caches and historical experiments. Do not retrain detectors or regenerate reusable artifacts without justification and approval.
- Report changed files, executed checks, actual results, limitations and next steps after each phase. Update the progress table in docs/PLAN_V5.md when appropriate.
Code Standards
- Maintain Python 3.11 compatibility; keep existing Python 3.13 CI checks where applicable. Ruff line length: 100 characters.
- Use descriptive, full names for files, functions, variables, CLI commands and configuration keys. Avoid abbreviations such as cfg, gt, img, pred and n_, except established technical terms and existing schema/API contracts.
- Write code, comments, docstrings and commit messages in English. Add type hints to public interfaces and docstrings where behavior is non-obvious.
- Prefer small, focused modules, explicit interfaces and simple implementations. Avoid duplicated logic and premature optimization.
- Keep runtime parameters in YAML configuration; do not hardcode thresholds, paths, cost weights or credentials.
- Resolve project paths through alce.configuration.resolve_path(...) and configs/paths.yaml. Preserve ALCE_ENV and ALCE_PATH_<KEY> overrides.
- Load manifests through the shared manifest loader so image paths resolve correctly across environments.
- Use shared preprocessing, feature extraction and inference logic for offline pipelines and the API. Test parity between them.
- Keep heavy dependencies (torch, ultralytics, transformers, cvat-sdk, streamlit) lazy-loaded or in optional dependency groups.
- Use structured logging, meaningful error messages and explicit validation. Do not silently swallow failures.
Research Integrity and Data Leakage
- Ground truth is permitted only for offline supervision generation and evaluation, never as an inference feature or input to routing, aggregation or decision-making.
- Respect the approved split protocol. Fit models, PCA, normalization and learned feature transforms on training data only; use validation for model selection and calibration data for calibration as specified in the current plan.
- Never use final-test results to tune methods, thresholds or hyperparameters. Preserve and disclose the reused-holdout status where applicable.
- Verify dataset versions, split hashes, class mapping, prediction alignment and artifact provenance. Do not silently change matching rules or target definitions.
- Record seeds, configuration, artifact versions and experimental settings. Compare against appropriate baselines and report negative results honestly.
- No human annotation-time measurements are available in this project. Label all proxy costs and simulated workloads explicitly; never present them as measured human time or actual time saved.
Execution and Artifacts
- Use Kaggle CLI for read-only resource discovery and verification when appropriate. Do not assume credentials, quotas, hardware or artifact availability.
- Obtain user approval before launching expensive Kaggle jobs, uploading private datasets, or modifying remote resources.
- Long-running jobs must support atomic writes, incremental outputs, sharding, resume and time limits where applicable (--shard i/N, --resume-from, --time-limit-hours).
- Record CLI execution time and resource usage in the appropriate compute_log.jsonl; retain configuration and provenance alongside experiment outputs.
- Keep Kaggle notebooks thin: call reusable package code rather than duplicating implementation in notebooks.
- Never expose API keys, tokens or secrets in code, logs, notebooks, Git history or chat. Use environment variables and Kaggle Secrets. Keep private datasets and artifacts private.
- Each person uses their own Kaggle account.
Testing and Quality Gates
Write tests alongside implementation. Cover normal cases, edge cases, invariants, empty inputs and offline/inference parity as appropriate.

Run before committing and at the end of each phase:
ruff format .
ruff check .
pytest -m "not slow"
- Commit only when all required checks pass. Report any skipped or unexecuted checks explicitly.
- Mark tests requiring real data, model weights or optional heavy dependencies as slow; skip cleanly when prerequisites are missing. CI must work with .[dev] without torch.
- Mock external services such as CVAT and Kaggle in automated tests. Never call real external APIs from unit tests.
- Use real-data smoke tests and experiment acceptance criteria from the approved plan when evaluating research phases. Passing unit tests does not establish model effectiveness.
Git and File Safety
- Work on the approved development or feature branch; follow the current plan's branch strategy. For V5, use v5 created from dev.
- Inspect Git status and diffs before editing or switching branches. Preserve existing user changes, including untracked files.
- Do not delete, reset, overwrite, stash or force-push user work without explicit approval. Do not merge or push unless requested.
- Keep commits focused, with descriptive English messages. Review diffs before committing, especially notebooks that may be open in an editor.
- Do not commit BDD data, weights, caches, data/, models/, experiments/, outputs/, .claude/, .env or credentials. Existing approved test fixtures under tests/fixtures/bdd/ are exempt.
- main receives reviewed changes through pull requests; do not commit directly to it.
Environment Notes
- YOLO26: use public prediction APIs (model.predict, boxes.xyxy, boxes.conf, boxes.cls); do not assume logits or conventional NMS outputs.
- DINOv3: account for CLS/register tokens and patch-grid dimensions; verify preprocessing and spatial alignment rather than hardcoding feature shapes.
- Windows: use UTF-8 for text output and configured cache paths. Avoid machine-specific paths in source code.
Communication
- Communicate with the user in Vietnamese; retain standard English technical terms.
- Explain important technical and research decisions in plain language, including assumptions and trade-offs.
- Inspect available evidence before asking questions. Ask only when missing information or approval materially affects correctness or safety.
- Clearly state when user action is required, such as Kaggle access, secrets setup, CVAT deployment or approval of a phase.