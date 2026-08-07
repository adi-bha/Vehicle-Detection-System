# Vehicle Detection MLOps — Foundational Tier

Batch inference pipeline for vehicle detection + license plate OCR, running
on AWS ECS Fargate. Originally a Jupyter notebook (HAAR cascade + EasyOCR)
built for security/facility monitoring; this repo productionizes it as a
containerized, scheduled batch job, following the same GitOps/CI-CD pattern
used for the HMS EKS project.

**Scope note:** this is the *foundational* tier. No serving API, no model
registry tool, no Kubernetes. See [Non-Goals](#non-goals) at the bottom.

---

## Architecture

```
                    ┌─────────────────────┐
   EventBridge  --> │  ECS Fargate Task    │
   (schedule)       │  (scheduled batch)   │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │     pipeline.py       │
                    │  (video I/O loop)     │
                    └──────────┬───────────┘
                     ┌─────────┴─────────┐
                     │                   │
              ┌──────▼──────┐     ┌──────▼──────┐
              │  detect.py   │     │   ocr.py     │
              │ (HAAR cascade)│    │(contour+OCR) │
              └──────────────┘     └──────────────┘
                     │                   │
                     └─────────┬─────────┘
                               │
                     detections.csv
                               │
                    ┌──────────▼───────────┐
                    │   S3 (detections/)    │
                    └───────────────────────┘
```

`detect.py` and `ocr.py` run **independently** per frame — plate OCR is not
scoped to car detection bounding boxes (matches the original notebook's
behavior; not a crop-then-OCR pipeline). `pipeline.py` is the only file with
I/O — video read, S3 write. `detect.py`/`ocr.py` are pure per-frame
functions with no side effects, so they're unit-testable in isolation.

---

## Repo structure

```
vehicle-mlops/
├── .github/workflows/
│   └── build-push.yml          # build image, tag w/ git SHA, push to ECR
├── models/
│   └── cars.xml                 # HAAR cascade, version-controlled
├── src/
│   ├── detect.py                 # car detection (HAAR cascade)
│   ├── ocr.py                    # plate localization + EasyOCR
│   └── pipeline.py               # entry point: video loop, output writer
├── infra/
│   └── iam-task-role-policy.json # least-privilege ECS task role policy
├── test-data/                    # sample videos (gitignored — see below)
├── Dockerfile
├── requirements.txt
├── .dockerignore
└── README.md
```

---

## Build status

| Component | Status |
|---|---|
| `detect.py` / `ocr.py` split from notebook | ✅ Done |
| `pipeline.py` (video loop, local CSV output) | ✅ Done |
| `cars.xml` cascade committed to `models/` | ✅ Done |
| Dockerfile | ⏳ Pending |
| S3 output writer (CSV/Parquet to `detections/*`) | ⏳ Pending |
| GitHub Actions build/push workflow | ⏳ Pending |
| IAM task role policy | ⏳ Pending |
| ECS Fargate task def + EventBridge schedule | ⏳ Pending |

---

## Local setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run against a local video file:

```bash
python src/pipeline.py test-data/sample.mp4 \
  --cascade models/cars.xml \
  --frame-skip 5 \
  --output detections.csv
```

- `--frame-skip` controls how many frames are processed (default: every
  frame). EasyOCR inference is the expensive step — for facility-monitoring
  footage where vehicles are in frame for multiple seconds, skipping frames
  is a reasonable cost/coverage tradeoff, not a correctness compromise.
- Output is a local CSV with columns: `timestamp, frame_id, plate_text,
  confidence, direction`. `direction` is currently always `null` — see
  Non-Goals.

---

## Model artifacts

- **`cars.xml` (HAAR cascade):** version-controlled directly in `models/`.
  Small, binary-stable, no need for a registry at this tier.
- **EasyOCR weights:** baked into the Docker image at build time
  (`easyocr.Reader(..., download_enabled=False)` — already set in
  `ocr.py`), so the Fargate task never fetches weights at runtime. Avoids
  cold-start latency and an external dependency on every task run.
- **Versioning:** no model registry (e.g. MLflow) at this tier. Images are
  tagged with the git SHA on push to ECR — that SHA is the de facto version
  identifier. This is a deliberate simplification: it works for a single
  model with infrequent updates, but has no lineage tracking and makes
  comparing two versions' outputs manual. That gap is the explicit reason
  to introduce a registry at the next tier, once there's a second model
  version (the HAAR→YOLO swap) to actually compare against.

---

## Output schema

Written to S3 under `s3://<bucket>/detections/` as CSV (Parquet is a
drop-in swap later if query volume justifies it — not needed yet):

| Field | Type | Notes |
|---|---|---|
| `timestamp` | ISO8601 string (UTC) | Wall-clock time the frame was processed, not embedded video timestamp |
| `frame_id` | int | Frame index within the source video |
| `plate_text` | string \| null | `null` if no plate located/read in this frame |
| `confidence` | float \| null | EasyOCR confidence score, `null` if no plate |
| `direction` | string \| null | Always `null` at this tier — no cross-frame tracking implemented (see Non-Goals) |

---

## Deployment steps (planned)

1. **Dockerize.** Single image: OpenCV + EasyOCR + deps, `ENTRYPOINT`
   invoking `src/pipeline.py`. EasyOCR weights downloaded once at build
   time, not runtime.
2. **CI: build + push to ECR.** GitHub Actions workflow, same shape as
   HMS's — on push to `main`, build image, tag with git SHA, push to ECR.
3. **IAM task role.** Least-privilege policy scoped to: `s3:GetObject` on
   `videos/*`, `s3:PutObject` on `detections/*`, on a single designated
   bucket. No wildcard bucket access.
4. **ECS Fargate task definition.** References the ECR image; task role
   attached from step 3. No always-on service — this is a scheduled task,
   not a long-running deployment.
5. **EventBridge schedule rule.** Triggers the Fargate task on a cron/rate
   schedule, passing the target video's S3 path as a task override
   (container command argument), not baked into the image.

Each of these lands as its own file (`Dockerfile`, `.github/workflows/build-push.yml`,
`infra/iam-task-role-policy.json`, ECS task def JSON, EventBridge rule) —
built and validated one at a time, not all at once.

---

## Non-Goals (deferred to later tiers)

- **Real-time/online inference.** Original notebook's stated vision; this
  build is offline/batch only. Explicit gap, not an oversight.
- **Model registry (MLflow).** Git-SHA image tagging is the placeholder —
  see [Model artifacts](#model-artifacts) above for why.
- **Model swap (HAAR → YOLO).** Tier-2 work.
- **Drift detection / monitoring dashboards.**
- **Kubernetes/EKS, GitOps (ArgoCD).** Deliberately ECS-only at this tier —
  batch inference doesn't need the operational overhead of a cluster.
- **`direction` (in/out) tracking.** HAAR gives per-frame bounding boxes
  with no identity persistence across frames — direction requires a
  centroid tracker or line-crossing logic that doesn't exist in the source
  notebook. Stubbed as `null` rather than fabricated.
