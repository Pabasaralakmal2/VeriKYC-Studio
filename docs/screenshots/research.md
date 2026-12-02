# Biometric Pipeline Research, Threshold Calibration & Fairness Notes

**Project:** VeriKYC Studio — Remote Biometric Onboarding Prototype  
**Focus:** Technical analysis of YuNet/SFace embeddings, Cosine Similarity distributions, per-subject fairness, and real-world deployment risks.

---

## 1. Why YuNet + SFace for Offline Remote KYC?
* **YuNet (Face Detection & 5-Point Alignment):** YuNet is a compact, anchor-free convolutional detector optimized for real-time CPU inference. Beyond bounding boxes, it outputs **5 anatomical landmarks** (both eye centers, nose tip, and both mouth corners). These landmarks are critical because raw bounding-box crops vary with head tilt; passing the 5 keypoints to `SFace.alignCrop` applies an affine transformation into a standardized `112 x 112` frontal face.
* **SFace (128-D Metric Learning):** SFace maps the aligned face onto a **128-dimensional hypersphere** trained with sigmoid-constrained hypersphere loss. Because the model optimizes angular separation between identities, **Cosine Similarity** is the natural comparison metric:
  $$\text{Cosine Similarity}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$
* **Dual-Metric Auditability:** Normalized L2 (Euclidean) distance is logged alongside Cosine Similarity so compliance reviewers and engineers can cross-check score stability.

---

## 2. Understanding the Score Distribution (45-Pair Experiment)
Evaluating all pairwise combinations across 4 subjects (**9 genuine pairs** and **36 imposter pairs**) revealed a clear structural separation:

* **Imposter Distribution (`Different People`):** All 36 pairs scored below **`0.35`**, with the majority clustering between `0.05` and `0.25`.
* **Genuine Distribution (`Same Person`):** All 9 pairs scored between **`0.5847` and `0.9601`**.
* **The Separation Valley (`0.35` – `0.58`):** Any single threshold inside this valley achieves `0.0%` FAR and `0.0%` FRR on this dataset. However, real-world KYC traffic is noisier than a 4-subject sample.

### Rationale for the 3-Band Policy (`0.28` / `0.42`)
* **High Cutoff (`0.42`):** Positioned safely above the imposter ceiling (`0.35`) to prevent false accepts while leaving substantial headroom below the lowest genuine score (`0.5847`) to accommodate real-world lighting and camera degradation.
* **Low Cutoff (`0.28`):** Creates a **Human Review Band (`0.28 – 0.41`)**. In our 45-pair test, **2 borderline imposter pairs** fell inside this upper tail and were automatically routed to a Compliance Officer for manual inspection rather than sitting unexamined near a hard boundary.

---

## 3. Fairness Analysis: "Who Gets Hurt" by Overly Strict Thresholds?
Aggregate metrics (like overall accuracy or a single EER) conceal how threshold choices affect individual users differently. In our per-subject breakdown:

| Subject | Genuine Pairs | Mean Score | Min Score | False Rejects @ `0.42` | False Rejects @ `0.75` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`person_1`** | 6 | `0.6731` | `0.6016` | `0` | `6 / 6 (100%)` |
| **`person_2`** | 1 | `0.9601` | `0.9601` | `0` | `0 / 1 (0%)` |
| **`person_3`** | 1 | `0.5847` | `0.5847` | `0` | `1 / 1 (100%)` |
| **`person_4`** | 1 | `0.7975` | `0.7975` | `0` | `0 / 1 (0%)` |

**Key Takeaways:**
1. **Zero Security Gain Past `0.58`:** On the FAR vs. FRR trade-off curve, raising the cutoff above `0.58` keeps FAR flat at `0.0%` while driving FRR up to **`77.8%`** at `0.75`.
2. **Environmental & Device Disparity:** Subjects photographed under varied indoor lighting, slight head pose changes, or lower-resolution front cameras (`person_1`, `person_3`) experience significantly lower cosine scores than subjects in bright, uniform lighting (`person_2`).
3. **Inclusive Design Response:** Rather than rejecting borderline users with an accusatory error message, VeriKYC Studio uses a lower `0.42` High Cutoff, a `0.28` Human Review Band, empathetic trilingual lighting tips, and a guaranteed 3-attempt escalation path to a human officer.

---

## 4. Known Failure Modes & Spoofing Risks
* **Lighting & Backlighting:** Strong overhead shadows or bright windows behind the applicant reduce YuNet landmark accuracy and compress SFace similarity scores.
* **Occlusion & Eyewear:** Thick-rimmed glasses, glare on lenses, masks, or hair covering the eyes degrade 5-point alignment.
* **Age Gap vs. Reference ID:** In Sri Lankan banking, a customer's NIC photo may be 10–15 years old. Aging naturally shifts genuine cosine scores downward, making the Human Review Band essential.
* **Presentation Attacks (Spoofing):** Because SFace operates on 2D RGB images without depth or temporal liveness cues, printed photos and screen replays remain a primary attack vector until a dedicated PAD module is added in production.