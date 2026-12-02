# Features Left Out on Purpose & Production Roadmap

**Project:** VeriKYC Studio — Remote Biometric Onboarding Prototype  
**Purpose:** Document deliberate scope boundaries for Challenge 2, explain the associated security/operational trade-offs, and outline what is required before deploying this prototype in a live Sri Lankan banking environment.

---

## 1. Liveness & Presentation Attack Detection (PAD)
* **Why It Was Left Out:** Challenge 2 explicitly scopes out liveness detection to focus on facial matching, threshold calibration, and human-in-the-loop governance.
* **Security Trade-Off:** Without passive depth/texture analysis or active challenge-response prompts (e.g., blink, head turn, randomized lighting reflection), a high-resolution printed photograph or smartphone screen replay held in front of a webcam can generate a valid 128-D SFace embedding and score above `0.42`.
* **Production Requirement:** Deploy an ISO/IEC 30107-3 compliant passive/active PAD gate **before** running SFace feature extraction, and reject spoofed frames prior to queuing them for compliance review.

---

## 2. National Identity Card (NIC) OCR & Document Tamper Detection
* **Why It Was Left Out:** Strictly avoided collecting, scanning, or storing real government-issued identity documents to comply with Challenge 2's privacy rules.
* **Operational Trade-Off:** In this prototype, the reference photo is enrolled directly as a clean portrait rather than extracted from a physical Sri Lankan NIC or passport. Real-world ID photos often suffer from hologram glare, lamination wear, and low print resolution, which lowers baseline similarity scores.
* **Production Requirement:** Integrate an offline document-capture SDK with glare detection, MRZ/barcode parsing, hologram verification, and face-crop super-resolution before comparing against live selfies.

---

## 3. Production Authentication, RBAC & Session Security
* **Why It Was Left Out:** Implemented role switching via a sidebar selector (`Onboarding Agent`, `Compliance Officer`, `System Admin`) so evaluators can test the entire cross-functional workflow offline without managing passwords or OAuth servers.
* **Security Trade-Off:** A client-side role switcher does not enforce real cryptographic authorization. In production, an onboarding agent could not be trusted to stay within a UI-only role boundary.
* **Production Requirement:** Enforce server-side JWT/OAuth2 authentication integrated with the bank's Active Directory / SSO, strict API-level RBAC middleware, and immutable, cryptographically signed audit logs.

---

## 4. Database Encryption at Rest & Biometric Template Protection
* **Why It Was Left Out:** Stored 128-D float vectors in a local SQLite database (`kyc_database.db`) to keep the prototype portable, inspectable, and zero-dependency.
* **Security Trade-Off:** Unencrypted biometric embeddings on disk pose a privacy risk if the host machine is compromised, as embeddings are permanent personal identifiers that cannot be reset like a password.
* **Production Requirement:** Migrate to an enterprise database (e.g., PostgreSQL with `pgvector` or encrypted blob storage) using **AES-256 encryption at rest** with Hardware Security Module (HSM) key management, TLS 1.3 in transit, and automated retention/deletion policies aligned with the **Sri Lanka Personal Data Protection Act (PDPA)**.

---

## 5. Large-Scale 1:N Deduplication & Concurrency
* **Why It Was Left Out:** VeriKYC Studio performs **1:1 verification** (comparing a live selfie against a claimed profile) on a single-node Uvicorn server.
* **Operational Trade-Off:** It does not perform 1:N deduplication across millions of existing bank customers to detect synthetic identities or duplicate accounts under different names.
* **Production Requirement:** Add an indexed approximate nearest-neighbor (ANN) vector search layer (e.g., FAISS or HNSW) behind a load-balanced, horizontally scaled inference service.