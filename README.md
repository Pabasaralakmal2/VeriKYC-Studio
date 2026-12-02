<div align="center">
  <img src="docs/assets/logo.png" alt="VeriKYC Studio Logo" width="200">
  <h1>VeriKYC Studio</h1>
  <p>Offline Remote KYC Facial Verification & Human-in-the-Loop Compliance Workbench</p>
</div>

---


<div align="center">


![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Starlette](https://img.shields.io/badge/Starlette-ASGI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%2B%20SFace-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Local%20Audit-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Offline-2EA043?style=for-the-badge)

*Incubator 2.0 — Challenge 2 Submission · Calibrated 3-Band Advisory Decision Engine*

</div>

---



**SquareHub x RUSL Incubation 2.0 | Challenge 2: KYC Database with Facial Recognition**  
**Applicant Track:** Software Developer (2nd Year Undergraduate)  
**Submission Archive:** `INCUB2_[StudentID]_[FirstName].zip`

---

## 1. Project Overview & Problem Context
In Sri Lankan banking and digital financial onboarding, remote Know-Your-Customer (KYC) verification must balance two competing risks:
1. **Security Risk (False Accepts):** Allowing an imposter to open an account using someone else's identity.
2. **Customer Exclusion & Friction (False Rejects):** Blocking legitimate rural or urban customers because of dim indoor lighting, older smartphone cameras, glasses, or slight head tilt.

**VeriKYC Studio** is a **100% offline, local-first remote KYC prototype** built to solve this trade-off. Following the core governance rule of Challenge 2—*"The system suggests. A compliance officer approves. It must never approve an account on its own"*—the application calculates a facial similarity score, routes applicants into three transparent risk bands, and places every verification in a human **Compliance Officer** queue for final sign-off.

### Application Interface Preview
![VeriKYC Studio Onboarding Workspace](docs/screenshots/ui_onboarding.png)
*Main VeriKYC Studio workspace showing the role sidebar, active 3-band policy gauge, trilingual selfie guide, and biometric verification outcome.*

---

## 2. How the Biometric Pipeline Works (In My Own Words)
Rather than treating facial recognition as a black-box wrapper, VeriKYC Studio uses a four-stage computer vision pipeline built on **OpenCV's Deep Neural Network (`dnn`) module** with two pre-trained ONNX models stored locally in `models/`:

1. **Stage 1 — Face Detection & 5-Point Keypoint Localization (`YuNet` — `face_detection_yunet_2023mar.onnx`):**  
   When an applicant's reference photo or live selfie is submitted, **YuNet** scans the image to detect the face bounding box, detection confidence score, and **5 anatomical facial landmarks**:
   - Right eye center
   - Left eye center
   - Nose tip
   - Right mouth corner
   - Left mouth corner  
   *Validation Rule:* If **zero faces** are detected (e.g., blurry frame or covered face) or **more than one face** appears in the frame, the system immediately rejects the capture with clear feedback before running any comparison.

2. **Stage 2 — Geometric Face Alignment (`SFace.alignCrop`):**  
   Real-world selfies rarely match the exact head angle of a reference photo. Using the 5 keypoints located by YuNet, OpenCV applies an affine geometric transformation (rotation, scaling, and cropping) to normalize the face into a standardized `112 x 112` frontal crop. This prevents natural head tilt from artificially lowering similarity scores.

3. **Stage 3 — 128-Dimensional Embedding Extraction (`SFace` — `face_recognition_sface_2021dec.onnx`):**  
   The aligned face crop is passed through the **SFace** convolutional neural network, which encodes facial geometry into a **128-dimensional floating-point vector (embedding)**. Instead of comparing raw pixels—which change drastically under different lighting—SFace compares structural facial features represented as 128 numbers.

4. **Stage 4 — Dual-Metric Similarity Scoring (`Cosine Similarity` & `L2 Distance`):**  
   The live selfie's 128-D vector ($\mathbf{A}$) is compared against the customer's stored 128-D reference vector ($\mathbf{B}$) using **Cosine Similarity** as the primary decision metric:
   $$\text{Cosine Similarity} = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$
   Values closer to **`1.00`** indicate the same person, while values near **`0.00`** indicate different people. Normalized **L2 (Euclidean) Distance** is computed alongside Cosine Similarity for audit transparency.

---

## 3. System Architecture & Role-Based Governance

### Separation of Duties (Cross-Functional Workflow)
To prevent internal collusion or threshold tampering during onboarding, VeriKYC Studio enforces role-based workspace views in the sidebar:

| Workspace Role | Accessible Views | Policy Slider Access | Responsibility in KYC Workflow |
| :--- | :--- | :--- | :--- |
| **Onboarding Agent** | `Customer Onboarding (Verify)`, `Enroll Reference Profile` | **Locked** (`0.42` / `0.28`) | Enrolls permissioned customer reference photos and captures live verification selfies during onboarding. Cannot alter cutoffs to force a pass. |
| **Compliance Officer** | `Compliance Queue` | **Unlocked** | Inspects side-by-side reference and live selfie images, reviews similarity scores and retry counts, records audit notes, and issues final **Approved** or **Rejected** sign-off. |
| **System Admin** | `Governance & Privacy` | **Locked** | Manages enrolled profiles and executes the permanent biometric data purge required before submission. |
| **All (Demo + Threshold Lab)** | All 5 Workspaces | **Unlocked** | Full evaluation mode enabling the **Threshold & Fairness Lab** to calibrate FAR/FRR cutoffs across batch datasets. |

![Compliance Officer Review Workbench](docs/screenshots/ui_compliance_queue.png)
*Compliance Officer review workbench showing side-by-side reference vs. selfie comparison, audit table toggle, and Approve/Reject audit controls.*

### Repository & File Structure
```text
KYC_Face_Project/
├── src/
│   ├── server.py                # Starlette/Uvicorn local API server and static frontend host
│   ├── face_engine.py           # YuNet detector, 5-point landmark visualizer, SFace 128-D encoder
│   ├── database.py              # Offline SQLite schema for profiles, 128-D vectors, and audit logs
│   └── static/
│       ├── index.html           # Pure HTML5 single-page workspace and role router
│       ├── styles.css           # Custom FinTech layout, dark sidebar, and 3-band decision cards
│       └── app.js               # Client-side state, webcam capture, HTML5 canvas charts, and audit table
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── docs/
│   ├── screenshots/             # UI screenshot captures referenced in README
│   ├── timeline.md              # Engineering milestones and development log
│   ├── left_out.md              # Features omitted on purpose and production security roadmap
│   └── research.md              # Threshold calibration notes, fairness analysis, and spoofing risks
├── results/
│   ├── threshold_summary.csv    # Swept FAR/FRR metrics from threshold 0.10 to 0.78
│   └── threshold_chart.png      # Score distribution histogram and FAR vs. FRR trade-off curve
├── sample_data/                 # Folder structure for offline pairwise threshold testing
├── requirements.txt             # Pinned Python dependencies
├── start_app.bat                # One-click Windows offline launcher
└── README.md                    # Complete project documentation
```

---

## 4. Threshold Experiment & Fairness Analysis

### Active 3-Band Decision Policy
A single hard cutoff forces every borderline selfie into either an unsafe auto-pass or an immediate rejection. VeriKYC Studio implements a **3-Band Advisory Policy** calibrated at **Low Cutoff = `0.28`** and **High Cutoff = `0.42`**:

| Cosine Score Band | System Classification | Customer-Facing Experience | Backend Compliance Routing |
| :--- | :--- | :--- | :--- |
| **$\ge 0.42$** | **Suggested Match** | Confirms initial biometric check passed in English, Sinhala, or Tamil | Queued in `PENDING` state for final Compliance Officer sign-off |
| **$0.28 - 0.41$** | **Human Review Band** | Reassures user that lighting/angle caused uncertainty; no blame assigned | Flagged for manual side-by-side inspection by Compliance Officer |
| **$< 0.28$** | **No Match / Retry** | Displays empathetic lighting & framing tips; allows up to **3 attempts** | Automatically escalates to mandatory officer review on Attempt #3 |

### Quantitative Results (45 Pairwise Comparisons)
Using the built-in **Threshold & Fairness Lab**, all pairwise image combinations across 4 subjects (**9 genuine same-person pairs** and **36 imposter different-person pairs**, totaling **45 pairs**) were evaluated:

- **Imposter Score Range (`Different People`):** All 36 imposter pairs scored below **`0.35`**.
- **Genuine Score Range (`Same Person`):** All 9 genuine pairs scored between **`0.5847` and `0.9601`**.
- **Zero-Error Separation Valley (`0.35` to `0.58`):** Setting the **High Cutoff at `0.42`** sits squarely inside the wide margin separating imposters from genuine users, yielding:
  - **False Accept Rate (FAR):** **`0.0%`** (`0 wrong accepts` out of 36 imposter pairs)
  - **False Reject Rate (FRR):** **`0.0%`** (`0 real rejects` out of 9 genuine pairs)
- **Value of the Human Review Buffer (`0.28` – `0.41`):** Even though zero imposters crossed `0.42`, **2 borderline imposter pairs** scored inside the `0.28 – 0.41` upper tail of the imposter distribution. The `0.28` Low Cutoff successfully intercepted both borderline pairs and routed them to human review rather than letting them sit near the decision boundary uninspected.

![Threshold & Fairness Lab Charts](results/threshold_chart.png)
*Score Distribution Histogram (left) and FAR vs. FRR Trade-Off Curve (right) generated by the Threshold & Fairness Lab across 45 pairs.*

### Per-Subject Fairness Breakdown ("Who Gets Hurt?")
Aggregate accuracy hides how threshold choices impact specific individuals. Breaking down genuine scores per subject demonstrates why overly aggressive thresholds harm real customers:

| Subject | Genuine Pairs | Mean Cosine Score | Min Cosine Score | False Rejects at `0.42` | False Rejects at `0.75` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`person_1`** | 6 | `0.6731` | `0.6016` | **0** | **6 of 6 (100%)** |
| **`person_2`** | 1 | `0.9601` | `0.9601` | **0** | **0 (0.0%)** |
| **`person_3`** | 1 | `0.5847` | `0.5847` | **0** | **1 of 1 (100%)** |
| **`person_4`** | 1 | `0.7975` | `0.7975` | **0** | **0 (0.0%)** |

**Analysis of Who Gets Hurt:**
- On the FAR vs. FRR trade-off curve, pushing the High Cutoff above `0.58` causes the **FRR curve (user friction)** to climb sharply (reaching **77.8% FRR** at `0.75`) while FAR remains flat at `0.0%`—meaning **increasing the threshold past `0.58` adds zero security benefit while actively hurting legitimate applicants**.
- Specifically, **`person_3`** (`0.5847`) and **`person_1`** (tested across 6 varied indoor lighting and pose conditions, mean `0.6731`, min `0.6016`) suffer **100% rejection** if the cutoff is raised to `0.75`, whereas **`person_2`** (`0.9601`) and **`person_4`** (`0.7975`) pass every time. Keeping the High Cutoff at **`0.42`** with a **`0.28` Human Review Band** protects users with varied lighting, glasses, or lower-resolution cameras without compromising security.
---

## 5. Privacy, Ethics & Mandatory Data Cleanup Declaration

In strict adherence to the **Challenge 2 Data & Privacy Rules**:
1. **Zero Real Identity Documents:** No real Sri Lankan National Identity Cards (NICs), passports, driver's licenses, or real customer records were collected, scanned, or stored at any point.
2. **100% Offline Execution (No Third-Party APIs):** Every stage—face detection, 128-D embedding extraction, SQLite database persistence, and chart rendering—executes locally on the host machine. No biometric images or vectors are ever transmitted over the internet.
3. **Confirmed Deletion of Personal Test Photos:** All personal and classmate test photos used during development and threshold testing **have been permanently deleted** from `sample_data/`, `registered_faces/`, `audit_captures/`, and `kyc_database.db` using the Admin **Governance & Privacy** purge function prior to packaging this submission.
4. **Empathetic, Non-Accusatory Customer UX:** Low-scoring selfies never accuse the user of fraud. Guidance in **English**, **Sinhala (සිංහල)**, and **Tamil (தமிழ்)** explains that shadows or camera angles commonly lower scores and offers a clear path to retry or request human officer review.

---

## 6. Intentional Scope Cuts ("Left Out on Purpose")
To focus engineering effort on biometric pipeline transparency, threshold calibration, and human-in-the-loop governance, the following production capabilities were intentionally omitted (detailed further in [`docs/left_out.md`](docs/left_out.md)):

- **Liveness & Presentation Attack Detection (PAD):** Challenge 2 explicitly excludes liveness detection. *Security Limitation:* Without passive depth analysis or active challenge-response (blink/head-turn), a printed high-resolution photo or smartphone screen replay held up to the webcam could still match a stored embedding. In production, a liveness gate must run **before** SFace encoding.
- **NIC Optical Character Recognition (OCR) & Document Tamper Checks:** Excluded to avoid handling sensitive government ID images and to keep the scope focused on facial comparison.
- **Production Authentication & RBAC Login:** Simulated via the sidebar **Workspace Role** switcher rather than building a password/OAuth user management system.
- **Database Encryption at Rest:** In production, the 128-D float vectors stored in SQLite/PostgreSQL would be encrypted using AES-256 with hardware-backed key management.

---

## 7. Quick Start Guide (100% Offline Execution)

### System Requirements
- **OS:** Windows 10 / 11 (or macOS / Linux with Python 3.10+)
- **Python:** Python 3.10 or 3.11
- **Dependencies (`requirements.txt`):** `starlette`, `uvicorn`, `python-multipart`, `opencv-python`, `numpy`, `pandas`
- **Network:** **None required** (verified with Wi-Fi disabled)

### Step-by-Step Launch Instructions
1. Extract `INCUB2_[StudentID]_[FirstName].zip` to a local folder (e.g., `D:\KYC_Face_Project`).
2. **Windows One-Click Launch:** Double-click **`start_app.bat`**, or open PowerShell in the project root and run:
   ```powershell
   .\venv\Scripts\Activate.ps1
   python src\server.py
   ```
3. Open **`http://127.0.0.1:8501`** in your browser.
4. **Testing the Workflow:**
   - **Enroll a Profile:** Switch **Workspace Role** to `Onboarding Agent` (or `All`), open **Enroll Reference Profile**, upload a test face photo (or use the webcam), tick the consent checkbox, and inspect the 5-point YuNet landmark alignment.
   - **Verify & Review:** Switch to **Customer Onboarding (Verify)** to test a selfie against the enrolled profile, then switch **Workspace Role** to `Compliance Officer` to inspect the side-by-side queue or audit table and approve or reject the ticket.
   - **Run Batch Threshold Lab:** Place at least 4 subject subfolders (`person_1/`, `person_2/`, etc.) with 2+ face photos each inside `sample_data/`, switch to **Threshold & Fairness Lab**, and click **Run / Refresh Dataset Evaluation**.

---

## 8. Supporting Documentation Index
- [`docs/timeline.md`](docs/timeline.md) — Project milestones, architectural decisions, and iteration log.
- [`docs/left_out.md`](docs/left_out.md) — Comprehensive list of omitted features, security trade-offs, and production roadmap.
- [`docs/research.md`](docs/research.md) — Research notes on YuNet/SFace embeddings, cosine similarity distributions, fairness across lighting/demographics, and presentation attack risks.

---

<div align="center">

### VeriKYC Studio
*Built for transparent, human-supervised remote identity verification.*

**Designed & Developed with ❤️ by Pabasara Lakmal**

[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?style=flat-square&logo=github)](https://github.com/Pabasaralakmal2)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/pabasara-lakmal-5719a8213)

</div>
