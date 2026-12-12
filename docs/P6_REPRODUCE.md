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
alce v5-cvat-sandbox-schema           # shows the attribute / label additions (dry run)
alce v5-cvat-sandbox-schema --apply   # adds them to the sandbox only (needs approval)
alce v5-cvat-round-trip               # creates sandbox tasks, exports, checks (needs approval)
alce v5-serve --cvat-write            # enables Create Task / Export Final in the UI
```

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
