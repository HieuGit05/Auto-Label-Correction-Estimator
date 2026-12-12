# V5 P6: reproducing the serving engine and the demo API

Models, experiments and data are not in Git. This page lists what the serving engine needs, how
to check that it is the locked P5 state, and how to run it. Every number the API returns in
seconds is a **simulated annotation cost estimate** (workflow model, cost profile `base_v1`),
never a measured human annotation time.

## 1. Required artifacts

`configs/v5/serving.yaml` (`manifest_files`) lists every run-time file. `alce v5-serving-manifest`
first verifies the 30 locked P5 hashes (`models/v5/final/final_protocol.json`), then writes
`models/v5/serving/manifest.json` with the size and SHA-256 of each file and the B2 cell grid
(45 x 80). `alce v5-serve` refuses to start when one hash differs.

| Root | Files | Origin |
|---|---|---|
| `models` | detector `detector/yolo26s_bdd/weights/best.pt`; heads A / B1 / B2 and the P2 count baseline; `v5/final/*` (protocol, calibration maps, severity priors) | P0 detector, P3 / P4 heads, P4.2 S5 lock |
| `experiments` | `v5/p1/diagnostics.json` (constant workflow efforts read by the engine); `v5/p5/*` (report, per-image / per-box / region tables, demo cases) | P1, P5 |
| `configs` | detector, aggregation, workflow, targets, severity, heads, serving | Git |

Evaluation Mode and the final_test image list also read data that is not hashed in the manifest
(they are inputs of the locked P5 run, already verified there): the BDD100K manifest and labels,
the cached final_test detector predictions (`data/predictions/final_test`), the final_test
supervision tables (`data/derived/v5/error_supervision/final_test`), the challenge membership
`experiments/v4/p6/challenge_membership.parquet` (sha256 pinned in
`configs/v5/p5_amendments.yaml`) and the BDD100K val images (`bdd_images_val`).

Each person restores these from their own Kaggle datasets (private); no artifact is uploaded by
this phase.

## 2. Commands

```
pip install -e .[api]
alce v5-serving-manifest            # writes models/v5/serving/manifest.json
alce v5-serving-parity --device cpu # experiments/v5/p6/serving_parity_cpu.json
alce v5-serving-parity --device cuda
alce v5-serve --device cpu          # http://127.0.0.1:8000/docs
```

Endpoints: `/v5/health`, `POST /v5/predict` (upload), `/v5/images`, `/v5/images/{id}`
(`?evaluation=true` attaches the GT-derived block after the inference answer),
`/v5/images/{id}/file`, `/v5/demo-cases`, `/v5/report`.

### Frontend (Annotation Intelligence Workspace)

```
cd frontend
npm install
npm run dev      # http://localhost:5173, proxies /api to 127.0.0.1:8000
npm run build    # typecheck + production build
```

Pages: Annotation Analysis (default), Demo Cases, Experiments, CVAT Tasks, Architecture,
Settings. Every value comes from the V5 API or the P5 report; the V3 pages stay in
`frontend/src/pages` but are no longer routed. The colour threshold
`visualization.suggested_action_threshold` (0.5, `configs/v5/serving.yaml`) is display-only.

### CVAT (local server, sandbox project `alce-sandbox-SIMULATED` only)

Credentials stay in `.env` on the server (`ALCE_CVAT_URL`, `ALCE_CVAT_ACCESS_TOKEN`, a Personal
Access Token from CVAT -> Profile -> Access tokens); they are never sent to the browser.

```
alce v5-cvat-check                    # read-only preflight -> experiments/v5/p6/cvat/preflight.json
alce v5-cvat-sandbox-schema           # saves schema/schema_before.json, shows the additions (dry run)
alce v5-cvat-sandbox-schema --apply   # adds them to the sandbox only (needs approval); saves
                                      # schema_after.json, applies twice, writes schema_applied.json
alce v5-cvat-round-trip               # creates sandbox tasks, exports, checks (needs approval)
alce v5-serve --cvat-write            # enables Create Task / Export Final in the UI
```

Every write first checks the sandbox: project id (`v5.sandbox_project_id`, 6), its configured name
and the `SIMULATED` suffix; any other project raises `PermissionError`, and an existing task with
the same name in another project is refused. The API is read-only unless started with
`--cvat-write`; the token is read from `.env` on the server and never logged or returned.

CVAT endpoints: `/v5/cvat/status`, `/v5/cvat/preview/{id}`, `POST /v5/cvat/tasks/{id}`,
`/v5/cvat/tasks/{id}/status`, `POST /v5/cvat/tasks/{id}/export-final`. Task content per
workflow: Quick Review = pre-labels only; Targeted = pre-labels + box flags + missing regions;
Full Review = pre-labels + assistive hints; Manual = empty task. The final export removes every
`alce_*` label and attribute.

## 3. Parity with the locked offline pipeline (P6.1, 40 final_test images)

Sample: every P5 demo case and the two largest route-regret images (20 unique images), plus 20
images drawn with seed 42. Tolerance declared before the run: 1e-6 (`configs/v5/serving.yaml`).

| Check | cuda | cpu |
|---|---|---|
| Boxes (head A parts, events), 504 pre-labels | exact (0) | exact (0) |
| Route / decision / sub-mode / both effort levels | 0 mismatches | 0 mismatches |
| All images in one batch vs P5 | 3e-14 | 0.006 s |
| One image per call vs P5 | 0.002 s | 0.006 s |
| One image per call vs one batch | 0.002 s | 6e-14 |
| Missing regions vs P5 | expected objects 4e-4 | one peak moved by one cell (16 px) |
| Detector re-run vs cached predictions | same box counts; 2 images change pre-label count; boxes up to 2.3 px, confidence 1e-3 | same counts; 7e-4 px, confidence 1.4e-6 |
| End-to-end (detector re-run) vs P5 | J up to 13.3 s on one image (a box crossing the 0.25 pre-label threshold); 0 decision mismatches | 0.006 s; 0 decision mismatches |

Causes (no model, threshold or policy was changed):

1. The offline P5 run stores the raw B2 cell probabilities as float16 before calibration
   (`head_scoring.score_region_head`). The engine applies the same rounding
   (`inference_engine.REGION_STORAGE_DTYPE`); without it the difference was 0.011 s.
2. float32 B2 convolutions differ between GPU batch sizes (cuDNN kernels) and between GPU and
   CPU; after float16 rounding a few cells land on the other side of a rounding step.
3. YOLO26s on the local GPU is not bit-identical to the cached predictions; on CPU it reproduces
   them to 7e-4 px. Hence the API defaults to `--device cpu` (deterministic: the same answer for
   one image or a batch).

The 1e-6 tolerance is therefore met only by the batch run on GPU; the single-image differences
above are reported as they are.

## 4. What the engine does not provide

* Critical residual errors are not predicted by the locked pipeline (P5 amendment: the
  severity-weighted / critical residual risk is GT-derived only). The API returns `null` in
  Inference Mode and the realized value in Evaluation Mode.
* The locked heads were trained and validated on 1280 x 720 BDD100K frames; other sizes get an
  `input_note`.
* The estimated saving against Manual Annotation mostly reflects having YOLO pre-labels; ALCE's
  own contribution is the expected decision benefit against always choosing Quick Review.
* The locked Targeted policy flags 0 pre-labels per image on final_test (P5 flags summary), so
  Targeted CVAT tasks carry missing-region flags but usually no box flags. No final_test image
  is routed to Manual Annotation.

## 5. P6.4: real CVAT integration (sandbox project 6, CVAT 2.74.1 local)

**Schema (additive, idempotent).** Before: 10 BDD labels (rectangle, no attributes). After:
the label `alce_check_region` and 22 `alce_*` attributes added; every existing label id, name,
type and attribute unchanged; a second `--apply` changed nothing
(`experiments/v5/p6/cvat/schema/`).

**Tasks.** `alce v5-cvat-round-trip` created one task per routed workflow, each from one
final_test image routed to it, plus a technical Manual fixture:

| Task | Workflow | Shapes sent | Final export |
|---|---|---|---|
| #88 | Quick Review | 10 pre-labels | 10 boxes |
| #89 | Targeted | 24 pre-labels (0 box flags) + 2 missing regions | 24 boxes |
| #90 | Full Review | 5 pre-labels (2 hinted `check_resize`) + 6 missing regions | 5 boxes |
| #91 | `ALCE-V5-MANUAL-TECHNICAL-TEST` | none (image only) | 0 boxes |

Task #91 is a **technical test fixture**: no final_test image is routed to Manual Annotation, so
it reuses the Quick Review image to test the empty-task path. It is not a model route and is
not part of any P5 result or statistic. Task #88 was created by an interrupted first run (the
image upload failed on an SDK attribute); the passing run reused it and uploaded its image and
shapes.

Checks per task, all met (`experiments/v5/p6/cvat/round_trip/round_trip_report.json`):
exported boxes match the plan (largest corner difference <= 0.005 px, same classes, same count,
0 attribute mismatches); a second run creates no duplicate (one task per name); the final
export contains no `alce_check_region` and no `alce_*` attribute; the status endpoint and
"Open in CVAT" point to the same task and the URL is reachable. The tasks were also opened in
the CVAT UI (screenshots below) without editing anything. Annotations are written through the
CVAT annotations API (labeled shapes), not by importing a dataset file.

**Targeted tasks carry no box flags: policy, not a mapping error.** `alce
v5-targeted-flag-check` (read-only, `experiments/v5/p6/targeted_flag_check.json`) recomputes,
with the policy's own functions, the benefit of flagging each final_test pre-label: benefit =
expected error cost x (lambda - 1) x detection gain - check seconds. A fully corrected box
costs at most 6.5 simulated s while a verify check costs 8 s, so the benefit is bounded by
-1.5 s: 0 of 146,567 pre-labels can be flagged (largest -4.64 s, median -7.17 s), although
33,560 (22.9 %) have an estimated error probability >= 0.5. On 40 Targeted images the engine,
the API payload and the CVAT plan carry the same flags (0). The estimated object errors are
shown as display hints (threshold 0.5, display-only) and in Full Review tasks; no flag was
added and the policy is unchanged.

## 6. P6.5: smoke test, latency, acceptance

```
alce v5-smoke-test --device cpu --limit 20   # experiments/v5/p6/smoke_cpu.json
alce v5-smoke-test --device cuda --limit 20
alce v5-targeted-flag-check
alce v5-p6-acceptance                        # experiments/v5/p6/p6_acceptance.json
```

The smoke test sends the 20 fixture images (`tests/fixtures/bdd/images`) through `POST
/v5/predict` (upload, live detector), checks the payload contract (no GT field, probabilities
in [0, 1], recommended workflow = lowest objective, counts consistent, heatmap shape), every
read endpoint, that Evaluation Mode refuses uploads, that CVAT is read-only and returns no
credential, and that re-analysing an image gives the same decision. Both devices: 0 payload
problems, 13/13 checks; CPU and GPU give the same decisions and pre-label counts on all 20
images (12 Quick Review, 8 Targeted).

Wall-clock latency on this laptop (Intel 12th-generation laptop CPU, RTX 4050 Laptop GPU), warm median /
p90 over 19 requests; this is machine time, not annotation time:

| Device | API request | Detector | Engine | Start-up | GPU peak memory |
|---|---|---|---|---|---|
| CPU | 0.37 / 0.39 s | 0.10 / 0.11 s | 0.25 / 0.27 s | 3.6 s | - |
| CUDA | 0.28 / 0.30 s | 0.02 / 0.06 s | 0.21 / 0.25 s | 4.4 s | 127 MB |

Every command is timed in `experiments/compute_log.jsonl`. Serving parity was re-run on both
devices and reproduces section 3 exactly.

Technical acceptance (`p6_acceptance.json`): 9 / 9 required criteria met - serving parity CPU
and CUDA (0 route / decision / level mismatches, boxes exact, artifact manifest verified;
one-image vs batch identity required on CPU, the API default, and reported as information on
GPU), detector re-run CPU and CUDA (no unmatched box, no class change), smoke CPU and CUDA,
CVAT schema additive and idempotent, CVAT round-trip, Targeted flag mapping. The strict 1e-6
numeric parity against P5 is information only (not met: 0.006 s CPU, 0.002 s GPU, section 3).
No model was trained and no threshold, cost profile, severity weight, policy or P5 result was
changed.

Screenshots (not in Git): `experiments/v5/p6/screenshots/` - CVAT tasks #89, #90 (box
attributes, `check_resize` box, missing region), #91 and project 6; ALCE Annotation Analysis
(Evaluation Mode), Targeted heatmap, Demo Cases, Experiments and the CVAT Tasks page.
