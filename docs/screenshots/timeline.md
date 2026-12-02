# Project Timeline & Engineering Iteration Log

**Project:** VeriKYC Studio — Remote Biometric Onboarding Prototype  
**Track:** SquareHub x RUSL Incubation 2.0 | Challenge 2: KYC Database with Facial Recognition

---

## Phase 1: Problem Framing & Biometric Pipeline Design
* **Core Governance Constraint:** Established the foundational rule that the AI engine is strictly **advisory**—it computes similarity scores and routes risk bands, while a human **Compliance Officer** always makes the final approval or rejection decision.
* **Offline Model Selection:** Evaluated lightweight, CPU-friendly ONNX models compatible with OpenCV's `dnn` module so the entire application runs 100% offline with zero third-party API calls:
  * **Detector:** `YuNet` (`face_detection_yunet_2023mar.onnx`) for fast bounding-box detection and 5-point anatomical landmark localization.
  * **Recognizer:** `SFace` (`face_recognition_sface_2021dec.onnx`) for affine alignment (`112 x 112`) and 128-dimensional embedding extraction.
* **Database Architecture:** Designed a local SQLite schema (`src/database.py`) to store enrolled customer reference profiles, 128-D embeddings, verification attempts, retry counters, and officer audit logs.

---

## Phase 2: Prototype v1 & Architectural Pivot
* **Initial Prototype:** Built an initial working version using Streamlit to validate the YuNet/SFace pipeline, SQLite persistence, and basic webcam capture.
* **Key Architectural Decision (Pivot to Pure HTML/CSS/JS + Starlette):**
  * *Why we pivoted:* Streamlit's full-page rerun model introduced UI latency, limited fine-grained layout control for side-by-side compliance reviews, and required extra telemetry configuration.
  * *New Architecture:* Refactored the backend to **Starlette + Uvicorn** (`src/server.py`) serving a zero-framework **HTML5 / CSS3 / Vanilla JavaScript** single-page interface (`src/static/`). This enabled instant browser-native webcam capture (`getUserMedia`), live HTML5 Canvas threshold charts, and a responsive FinTech workspace.

---

## Phase 3: Governance, UX & Compliance Features
* **Role-Based Access Control (RBAC):** Implemented four workspace views (`Onboarding Agent`, `Compliance Officer`, `System Admin`, and `All / Threshold Lab`) to enforce separation of duties and lock policy sliders for onboarding agents.
* **3-Band Advisory Policy:** Replaced binary pass/fail logic with a 3-band routing system (`Suggested Match`, `Human Review Band`, `No Match / Retry`) and a 3-attempt escalation workflow.
* **Empathetic Trilingual UX:** Added non-accusatory customer guidance in **English**, **Sinhala (සිංහල)**, and **Tamil (தமிழ்)** to reduce customer friction under poor lighting or older smartphone cameras.
* **Compliance Audit Tools:** Added a toggleable **Audit Table** view alongside Review Cards in the Compliance Queue, plus a one-click **Export Table Report (.html)** generator for offline compliance record-keeping.

---

## Phase 4: Threshold Calibration & Dataset Validation
* **Batch Evaluation Engine:** Built the **Threshold & Fairness Lab** to sweep Cosine Similarity thresholds from `0.10` to `0.78` across all pairwise combinations in `sample_data/`.
* **Data Hygiene Catch:** During testing, the lab surfaced mislabeled/overlapping subject folders (initially producing a 25% FAR and 10% FRR). Auditing the pairwise breakdown isolated the misplaced files and validated the lab's diagnostic value.
* **Final Calibration (45 Pairs):** Re-ran the cleaned 4-subject dataset (9 genuine pairs, 36 imposter pairs), confirming a clean separation valley (`0.35` to `0.58`) and locking the active policy at **Low Cutoff = `0.28`** and **High Cutoff = `0.42`** (`0.0%` FAR, `0.0%` FRR, `2` borderline imposters routed to human review).

---

## Phase 5: Code Cleanup, Documentation & Privacy Purge
* **Codebase Polish:** Standardized module structure, removed redundant comments, and verified offline launch via `start_app.bat`.
* **Documentation:** Authored `README.md`, `docs/timeline.md`, `docs/left_out.md`, and `docs/research.md`, and captured verified UI and chart screenshots.
* **Mandatory Privacy Cleanup:** Executed the Admin **Governance & Privacy** purge to permanently remove all personal test photos and local SQLite records prior to packaging the final submission archive.