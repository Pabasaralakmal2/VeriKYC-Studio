import os, glob
from datetime import datetime
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from database import (init_db, save_user, get_user, list_users, delete_user, count_user_attempts,
    log_verification, get_logs, update_officer_decision, purge_all_data, REG_FACES_DIR, AUDIT_FACES_DIR)
from face_engine import FaceEngine

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_DATA_DIR = os.path.join(BASE_DIR, "sample_data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

st.set_page_config(page_title="VeriKYC Studio | Remote Identity Verification", layout="wide", initial_sidebar_state="expanded")
init_db()

css_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.css")
if os.path.exists(css_file):
    with open(css_file, "r", encoding="utf-8") as f:
        st.markdown("<style>" + f.read() + "</style>", unsafe_allow_html=True)

@st.cache_resource
def load_engine():
    return FaceEngine()

engine = load_engine()

COPY = {
    "English": {
        "lbl": "English", "g_t": "Quick Selfie Framing Guide",
        "g": ["Center your face inside the frame at eye level", "Face a light source (avoid bright windows behind you)", "Remove dark sunglasses or face coverings"],
        "m_t": "Initial Biometric Check Passed", "m_b": "Your selfie closely matches your registered reference photo. Queued for final Compliance Officer sign-off.",
        "r_t": "Routed to Human Compliance Officer", "r_b": "Our automated check could not confirm your selfie with full certainty (common with lighting, glasses, or camera angle changes). A human officer will review it shortly.",
        "n_t": "We Could Not Confirm Your Selfie Automatically", "n_b": "This is not an accusation and does not mean anything is wrong with your identity. Shadows or angles often cause low scores. Please retry in brighter front-facing light, or let an officer review it."
    },
    "Sinhala": {
        "lbl": "\u0dc3\u0dd2\u0d82\u0dc4\u0dbd (Sinhala)", "g_t": "\u0dc3\u0dd9\u0dbd\u0dca\u0dc6\u0dd2 \u0da1\u0dcf\u0dba\u0dcf\u0dbb\u0dd6\u0db4 \u0d8b\u0db4\u0daf\u0dd9\u0dc3\u0dca",
        "g": ["\u0db8\u0dd4\u0dc4\u0dd4\u0dab \u0d9a\u0dd0\u0db8\u0dbb\u0dcf\u0dc0 \u0db8\u0dd0\u0daf\u0da7 \u0d9a\u0dd9\u0dc5\u0dd2\u0db1\u0dca \u0dad\u0db6\u0dcf \u0d9c\u0db1\u0dca\u0db1", "\u0db8\u0dd4\u0dc4\u0dd4\u0dab\u0da7 \u0dc4\u0ddc\u0db3\u0dd2\u0db1\u0dca \u0d86\u0dbd\u0ddd\u0d9a\u0dba \u0dc0\u0dd0\u0da7\u0dd9\u0db1 \u0dc3\u0dca\u0dae\u0dcf\u0db1\u0dba\u0d9a \u0dc3\u0dd2\u0da7\u0dd2\u0db1\u0dca\u0db1", "\u0d85\u0db3\u0dd4\u0dbb\u0dd4 \u0d85\u0dc0\u0dca \u0d9a\u0dab\u0dca\u0dab\u0dcf\u0da9\u0dd2 \u0d89\u0dc0\u0dad\u0dca \u0d9a\u0dbb\u0db1\u0dca\u0db1"],
        "m_t": "\u0db8\u0dd6\u0dbd\u0dd2\u0d9a \u0db4\u0dbb\u0dd3\u0d9a\u0dca\u0dc2\u0dcf\u0dc0 \u0dc3\u0dcf\u0dbb\u0dca\u0dae\u0d9a\u0dba\u0dd2", "m_b": "\u0d94\u0db6\u0d9c\u0dda \u0dc3\u0dd9\u0dbd\u0dca\u0dc6\u0dd2 \u0da1\u0dcf\u0dba\u0dcf\u0dbb\u0dd6\u0db4\u0dba \u0dbd\u0dd2\u0dba\u0dcf\u0db4\u0daf\u0dd2\u0d82\u0da0\u0dd2 \u0da1\u0dcf\u0dba\u0dcf\u0dbb\u0dd6\u0db4\u0dba \u0dc3\u0db8\u0d9f \u0d9c\u0dd0\u0dc5\u0db4\u0dda. \u0d85\u0dc0\u0dc3\u0dcf\u0db1 \u0d85\u0db1\u0dd4\u0db8\u0dd0\u0dad\u0dd2\u0dba \u0dc3\u0db3\u0dc4\u0dcf \u0db1\u0dd2\u0dbd\u0db0\u0dcf\u0dbb\u0dd2\u0dba\u0dd9\u0d9a\u0dd4 \u0dc0\u0dd9\u0dad \u0dba\u0ddc\u0db8\u0dd4 \u0d9a\u0dbb \u0d87\u0dad.",
        "r_t": "\u0db1\u0dd2\u0dbd\u0db0\u0dcf\u0dbb\u0dd2\u0dba\u0dd9\u0d9a\u0dd4\u0d9c\u0dda \u0db4\u0dbb\u0dd3\u0d9a\u0dca\u0dc2\u0dcf\u0dc0\u0da7 \u0dba\u0ddc\u0db8\u0dd4 \u0d9a\u0dbb\u0db1 \u0dbd\u0daf\u0dd3", "r_b": "\u0d86\u0dbd\u0ddd\u0d9a\u0dba \u0dc4\u0ddd \u0d9a\u0dd0\u0db8\u0dbb\u0dcf \u0d9a\u0ddd\u0dab\u0dba \u0db1\u0dd2\u0dc3\u0dcf \u0dc3\u0dca\u0dc0\u0dba\u0d82\u0d9a\u0dca\u200d\u0dbb\u0dd3\u0dba\u0dc0 \u0dad\u0dc4\u0dc0\u0dd4\u0dbb\u0dd4 \u0d9a\u0dd2\u0dbb\u0dd3\u0db8\u0da7 \u0db1\u0ddc\u0dc4\u0dd0\u0d9a\u0dd2 \u0dc0\u0dd2\u0dba. \u0db1\u0dd2\u0dbd\u0db0\u0dcf\u0dbb\u0dd2\u0dba\u0dd9\u0d9a\u0dd4 \u0d89\u0d9a\u0dca\u0db8\u0db1\u0dd2\u0db1\u0dca \u0db4\u0dbb\u0dd3\u0d9a\u0dca\u0dc2\u0dcf \u0d9a\u0dbb\u0db1\u0dd4 \u0d87\u0dad.",
        "n_t": "\u0da1\u0dcf\u0dba\u0dcf\u0dbb\u0dd6\u0db4\u0dba \u0dad\u0dc4\u0dc0\u0dd4\u0dbb\u0dd4 \u0d9a\u0dd2\u0dbb\u0dd3\u0db8\u0da7 \u0db1\u0ddc\u0dc4\u0dd0\u0d9a\u0dd2 \u0dc0\u0dd2\u0dba", "n_b": "\u0db8\u0dd9\u0dba \u0d94\u0db6\u0d9c\u0dda \u0dc0\u0dbb\u0daf\u0d9a\u0dca \u0db1\u0ddc\u0dc0\u0dda. \u0d85\u0da9\u0dd4 \u0d86\u0dbd\u0ddd\u0d9a\u0dba \u0db1\u0dd2\u0dc3\u0dcf \u0db8\u0dd9\u0dba \u0dc3\u0dd2\u0daf\u0dd4\u0dc0\u0dd2\u0dba \u0dc4\u0dd0\u0d9a. \u0dc4\u0ddc\u0db3 \u0d86\u0dbd\u0ddd\u0d9a\u0dba\u0d9a\u0dca \u0dba\u0da7\u0dad\u0dda \u0db1\u0dd0\u0dc0\u0dad \u0d8b\u0dad\u0dca\u0dc3\u0dcf\u0dc4 \u0d9a\u0dbb\u0db1\u0dca\u0db1."
    },
    "Tamil": {
        "lbl": "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd (Tamil)", "g_t": "\u0b9a\u0bc6\u0bb2\u0bcd\u0b83\u0baa\u0bbf \u0bb5\u0bb4\u0bbf\u0b95\u0bbe\u0b9f\u0bcd\u0b9f\u0bbf",
        "g": ["\u0bae\u0bc1\u0b95\u0ba4\u0bcd\u0ba4\u0bc8 \u0b95\u0bc7\u0bae\u0bb0\u0bbe\u0bb5\u0bbf\u0ba9\u0bcd \u0bae\u0bc8\u0baf\u0ba4\u0bcd\u0ba4\u0bbf\u0bb2\u0bcd \u0ba8\u0bc7\u0bb0\u0bbe\u0b95 \u0bb5\u0bc8\u0b95\u0bcd\u0b95\u0bb5\u0bc1\u0bae\u0bcd", "\u0bae\u0bc1\u0b95\u0ba4\u0bcd\u0ba4\u0bbf\u0bb2\u0bcd \u0ba8\u0bb2\u0bcd\u0bb2 \u0bb5\u0bc6\u0bb3\u0bbf\u0b9a\u0bcd\u0b9a\u0bae\u0bcd \u0baa\u0b9f\u0bc1\u0bae\u0bcd\u0baa\u0b9f\u0bbf \u0ba8\u0bbf\u0bb1\u0bcd\u0b95\u0bb5\u0bc1\u0bae\u0bcd", "\u0b95\u0bb0\u0bc1\u0baa\u0bcd\u0baa\u0bc1 \u0b95\u0ba3\u0bcd\u0ba3\u0bbe\u0b9f\u0bbf\u0b95\u0bb3\u0bc8 \u0b85\u0b95\u0bb1\u0bcd\u0bb1\u0bb5\u0bc1\u0bae\u0bcd"],
        "m_t": "\u0b86\u0bb0\u0bae\u0bcd\u0baa \u0b9a\u0bb0\u0bbf\u0baa\u0bbe\u0bb0\u0bcd\u0baa\u0bcd\u0baa\u0bc1 \u0bb5\u0bc6\u0bb1\u0bcd\u0bb1\u0bbf", "m_b": "\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd \u0b9a\u0bc6\u0bb2\u0bcd\u0b83\u0baa\u0bbf \u0baa\u0ba4\u0bbf\u0bb5\u0bc1 \u0baa\u0bc1\u0b95\u0bc8\u0baa\u0bcd\u0baa\u0b9f\u0ba4\u0bcd\u0ba4\u0bc1\u0b9f\u0ba9\u0bcd \u0baa\u0bca\u0bb0\u0bc1\u0ba8\u0bcd\u0ba4\u0bc1\u0b95\u0bbf\u0bb1\u0ba4\u0bc1. \u0b85\u0ba4\u0bbf\u0b95\u0bbe\u0bb0\u0bbf \u0b92\u0baa\u0bcd\u0baa\u0bc1\u0ba4\u0bb2\u0bc1\u0b95\u0bcd\u0b95\u0bbe\u0b95 \u0b85\u0ba9\u0bc1\u0baa\u0bcd\u0baa\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0bc1\u0bb3\u0bcd\u0bb3\u0ba4\u0bc1.",
        "r_t": "\u0b85\u0ba4\u0bbf\u0b95\u0bbe\u0bb0\u0bbf \u0b86\u0baf\u0bcd\u0bb5\u0bc1\u0b95\u0bcd\u0b95\u0bc1 \u0b85\u0ba9\u0bc1\u0baa\u0bcd\u0baa\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0bc1\u0bb3\u0bcd\u0bb3\u0ba4\u0bc1", "r_b": "\u0bb5\u0bc6\u0bb3\u0bbf\u0b9a\u0bcd\u0b9a\u0bae\u0bcd \u0b95\u0bbe\u0bb0\u0ba3\u0bae\u0bbe\u0b95 \u0ba4\u0bbe\u0ba9\u0bbe\u0b95 \u0b89\u0bb1\u0bc1\u0ba4\u0bbf\u0baa\u0bcd\u0baa\u0b9f\u0bc1\u0ba4\u0bcd\u0ba4 \u0bae\u0bc1\u0b9f\u0bbf\u0baf\u0bb5\u0bbf\u0bb2\u0bcd\u0bb2\u0bc8. \u0b85\u0ba4\u0bbf\u0b95\u0bbe\u0bb0\u0bbf \u0bb5\u0bbf\u0bb0\u0bc8\u0bb5\u0bbf\u0bb2\u0bcd \u0b86\u0baf\u0bcd\u0bb5\u0bc1 \u0b9a\u0bc6\u0baf\u0bcd\u0bb5\u0bbe\u0bb0\u0bcd.",
        "n_t": "\u0baa\u0bc1\u0b95\u0bc8\u0baa\u0bcd\u0baa\u0b9f\u0ba4\u0bcd\u0ba4\u0bc8 \u0b89\u0bb1\u0bc1\u0ba4\u0bbf\u0baa\u0bcd\u0baa\u0b9f\u0bc1\u0ba4\u0bcd\u0ba4 \u0bae\u0bc1\u0b9f\u0bbf\u0baf\u0bb5\u0bbf\u0bb2\u0bcd\u0bb2\u0bc8", "n_b": "\u0b87\u0ba4\u0bc1 \u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd \u0ba4\u0bb5\u0bb1\u0bc1 \u0b85\u0bb2\u0bcd\u0bb2. \u0ba8\u0bb2\u0bcd\u0bb2 \u0bb5\u0bc6\u0bb3\u0bbf\u0b9a\u0bcd\u0b9a\u0ba4\u0bcd\u0ba4\u0bbf\u0bb2\u0bcd \u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0bae\u0bc1\u0baf\u0bb1\u0bcd\u0b9a\u0bbf\u0b95\u0bcd\u0b95\u0bb5\u0bc1\u0bae\u0bcd."
    }
}

def pil_to_bgr(pil_img):
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

def save_bgr_image(image_bgr, folder, prefix):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg")
    cv2.imwrite(path, image_bgr)
    return path

def render_spectrum_bar(score, low_t, high_t):
    sp = max(0.0, min(1.0, score)) * 100.0
    lp = max(2.0, min(96.0, low_t * 100.0))
    hp = max(lp + 2.0, min(98.0, high_t * 100.0))
    return f"""<div style="margin:0.9rem 0; background:#FFF; border:1px solid #E2E8F0; border-radius:10px; padding:0.85rem;">
        <div style="display:flex; justify-content:space-between; font-size:0.76rem; font-weight:700; color:#475569; margin-bottom:5px;">
            <span>0.00 (Different)</span><span>Similarity Spectrum &amp; Cutoff Bands</span><span>1.00 (Identical)</span></div>
        <div style="height:20px; width:100%; border-radius:999px; overflow:hidden; display:flex; border:1px solid #CBD5E1;">
            <div style="width:{lp:.1f}%; background:#FCA5A5;"></div>
            <div style="width:{hp-lp:.1f}%; background:#FCD34D;"></div>
            <div style="width:{100-hp:.1f}%; background:#6EE7B7;"></div></div>
        <div style="position:relative; height:24px; margin-top:4px; font-size:0.74rem; font-weight:700;">
            <div style="position:absolute; left:{sp:.1f}%; transform:translateX(-50%); background:#0F172A; color:#FFF; padding:2px 8px; border-radius:6px;">Score: {score:.4f}</div></div></div>"""

with st.sidebar:
    st.markdown("## Workspace Role")
    role_mode = st.radio("Active Role View", ["All (Demo + Threshold Lab)", "Onboarding Agent", "Compliance Officer", "Admin"])
    st.divider()
    st.markdown("## VeriKYC Policy Engine")
    if role_mode in ["All (Demo + Threshold Lab)", "Compliance Officer"]:
        st.caption("Adjust decision boundaries live to observe FAR vs. FRR trade-offs.")
        high_thresh = st.slider("High Cutoff (Suggested Match)", 0.20, 0.80, 0.42, 0.01)
        low_thresh = st.slider("Low Cutoff (Human Review Band)", 0.10, float(high_thresh), min(0.28, float(high_thresh)), 0.01)
    else:
        high_thresh, low_thresh = 0.42, 0.28
        st.caption("Threshold sliders locked for this role (separation of duties).")
    st.markdown(f"""<div style="background:#1E293B; border:1px solid #334155; border-radius:10px; padding:0.8rem; margin:0.6rem 0; font-size:0.82rem;">
        <div style="font-weight:700; color:#F8FAFC; margin-bottom:4px;">ACTIVE 3-BAND POLICY</div>
        <div style="color:#6EE7B7;">&#9679; &ge; {high_thresh:.2f} : Suggested Match</div>
        <div style="color:#FCD34D;">&#9679; {low_thresh:.2f} - {high_thresh-0.01:.2f} : Human Review</div>
        <div style="color:#FCA5A5;">&#9679; &lt; {low_thresh:.2f} : No Match / Retry</div></div>""", unsafe_allow_html=True)
    st.caption("Detector: YuNet | Encoder: SFace 128-D | 100% Offline")
    pending_count = len(get_logs("PENDING"))
    s1, s2 = st.columns(2)
    s1.metric("Profiles", len(list_users()))
    s2.metric("Pending", pending_count)

st.markdown("""<div class="topbar"><div><div class="topbar-title">VeriKYC Studio &mdash; Remote Biometric Onboarding</div>
    <p class="topbar-sub">Advisory facial verification prototype with human-in-the-loop compliance governance</p></div>
    <div><span class="badge-teal">OFFLINE LOCAL ENGINE</span><span class="badge-blue">COMPLIANCE SIGN-OFF REQUIRED</span></div></div>""", unsafe_allow_html=True)

nav = ["Customer Onboarding (Verify)", "Enroll Reference Profile", f"Compliance Queue ({pending_count})", "Threshold & Fairness Lab", "Governance & Privacy"]
role_tabs = {"All (Demo + Threshold Lab)": nav, "Onboarding Agent": [nav[0], nav[1]], "Compliance Officer": [nav[2]], "Admin": [nav[4]]}
view = st.radio("Nav", role_tabs[role_mode], horizontal=True, label_visibility="collapsed")
if view == nav[0]:
    users = list_users()
    if not users:
        st.info("No reference profiles yet. Open **Enroll Reference Profile** first.")
    else:
        c1, c2 = st.columns([1.05, 1.35], gap="large")
        with c1:
            with st.container(border=True):
                lk = st.radio("Language", ["English", "Sinhala", "Tamil"], format_func=lambda k: COPY[k]["lbl"], horizontal=True)
                txt = COPY[lk]
                st.markdown("<span class='step-chip'>STEP 1 &bull; SELECT PROFILE</span>", unsafe_allow_html=True)
                umap = {f"{u[0]} - {u[1]}": u[0] for u in users}
                sid = umap[st.selectbox("Profile", list(umap.keys()), label_visibility="collapsed")]
                st.caption(f"Verification Attempt: **#{count_user_attempts(sid) + 1}** (Policy: 3 tries before mandatory officer review)")
                st.markdown("<span class='step-chip'>STEP 2 &bull; FRAMING GUIDE</span>", unsafe_allow_html=True)
                st.markdown(f"<div style='background:#F8FAFC; border:1px solid #CBD5E1; border-radius:10px; padding:0.75rem; margin-bottom:0.7rem;'><b>{txt['g_t']}</b><ul style='margin:4px 0 0 0; padding-left:1.1rem; font-size:0.83rem;'><li>{txt['g'][0]}</li><li>{txt['g'][1]}</li><li>{txt['g'][2]}</li></ul></div>", unsafe_allow_html=True)
                st.markdown("<span class='step-chip'>STEP 3 &bull; CAPTURE SELFIE</span>", unsafe_allow_html=True)
                src = st.radio("Src", ["Upload Selfie", "Use Webcam"], horizontal=True, label_visibility="collapsed", key="vsrc")
                sfile = st.file_uploader("Upload", type=["jpg","jpeg","png"], key="vu") if src == "Upload Selfie" else st.camera_input("Selfie", key="vc")
                go = st.button("Verify Identity Now", type="primary", width="stretch")
        with c2:
            with st.container(border=True):
                st.subheader("Biometric Verification Outcome")
                if go and sfile:
                    ud = get_user(sid)
                    sbgr = pil_to_bgr(Image.open(sfile))
                    semb, sann, dconf, msg = engine.process_image(sbgr)
                    if semb is None:
                        st.error(msg)
                    else:
                        cs, l2, code, _ = engine.compare(ud["embedding"], semb, high_thresh, low_thresh)
                        spath = save_bgr_image(sbgr, AUDIT_FACES_DIR, f"selfie_{sid}")
                        lid, att = log_verification(ud["user_id"], ud["name"], cs, l2, high_thresh, low_thresh, code, spath)
                        ic1, ic2 = st.columns(2)
                        if ud["ref_image_path"] and os.path.exists(ud["ref_image_path"]):
                            ic1.image(Image.open(ud["ref_image_path"]), caption=f"Reference ({ud['user_id']})", width="stretch")
                        ic2.image(sann, caption=f"Aligned Selfie ({dconf*100:.1f}%)", width="stretch")
                        st.markdown(render_spectrum_bar(cs, low_thresh, high_thresh), unsafe_allow_html=True)
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Cosine Score", f"{cs:.4f}")
                        m2.metric("L2 Distance", f"{l2:.4f}")
                        m3.metric("Ticket", f"#{lid} (Try #{att})")
                        if code == "MATCH": st.markdown(f"<div class='res-match'><b>{txt['m_t']}</b><br>{txt['m_b']}</div>", unsafe_allow_html=True)
                        elif code == "REVIEW": st.markdown(f"<div class='res-review'><b>{txt['r_t']}</b><br>{txt['r_b']}</div>", unsafe_allow_html=True)
                        else: st.markdown(f"<div class='res-nomatch'><b>{txt['n_t']}</b><br>{txt['n_b']}</div>", unsafe_allow_html=True)
                else:
                    st.info("Select a profile and submit a selfie on the left to inspect landmark alignment and the 3-band score.")

elif view == nav[1]:
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Enroll Customer Reference Profile")
            st.caption("Use permissioned test photos or public datasets only. Never upload real NICs.")
            rid = st.text_input("Customer ID *", placeholder="e.g., CUST-001")
            rname = st.text_input("Full Name *", placeholder="e.g., Nimal Perera")
            g1, g2 = st.columns(2)
            rtag = g1.selectbox("Test Condition Tag", ["Standard", "Glasses", "Dim Light", "Bright Light", "Group A", "Group B"])
            rnote = g2.text_input("Notes", placeholder="e.g., Front-facing indoor")
            rsrc = st.radio("Source", ["Upload Photo", "Use Webcam"], horizontal=True, key="rsrc")
            rfile = st.file_uploader("Image", type=["jpg","jpeg","png"], key="ru") if rsrc == "Upload Photo" else st.camera_input("Photo", key="rc")
            ok = st.checkbox("I confirm this is a permissioned test photo (not a real NIC) and consent to local embedding extraction.")
            sub = st.button("Extract Embedding & Save Profile", type="primary", width="stretch")
    with c2:
        with st.container(border=True):
            st.subheader("YuNet 5-Point Landmark Alignment")
            if sub:
                if not rid.strip() or not rname.strip() or not rfile or not ok:
                    st.warning("Fill in ID, Name, Photo, and tick the consent box.")
                else:
                    ibgr = pil_to_bgr(Image.open(rfile))
                    emb, ann, dconf, msg = engine.process_image(ibgr)
                    if emb is None: st.error(msg)
                    else:
                        sp = save_bgr_image(ibgr, REG_FACES_DIR, f"ref_{rid.strip()}")
                        save_user(rid.strip(), rname.strip(), rnote.strip(), rtag, emb, sp)
                        st.image(ann, caption=f"Landmark Alignment Verified ({dconf*100:.1f}%)", width="stretch")
                        st.success(f"Enrolled **{rname.strip()}** (`{rid.strip()}`).")
            else:
                st.info("YuNet locates the face and 5 keypoints (eyes, nose, mouth corners), aligns the crop, and SFace encodes a 128-D vector.")

elif view == nav[2]:
    st.subheader("Compliance Officer Review Workbench")
    st.caption("Governance Rule: AI provides an advisory score only. Every applicant requires human approval.")
    all_l = get_logs("ALL")
    pend = [l for l in all_l if l["officer_status"] == "PENDING"]
    appr = [l for l in all_l if l["officer_status"] == "APPROVED"]
    rejc = [l for l in all_l if l["officer_status"] == "REJECTED"]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"<div class='kpi-card'><div class='kpi-label'>Total Checks</div><div class='kpi-val'>{len(all_l)}</div></div>", unsafe_allow_html=True)
    k2.markdown(f"<div class='kpi-card'><div class='kpi-label'>Pending Review</div><div class='kpi-val'>{len(pend)}</div></div>", unsafe_allow_html=True)
    k3.markdown(f"<div class='kpi-card'><div class='kpi-label'>Approved</div><div class='kpi-val'>{len(appr)}</div></div>", unsafe_allow_html=True)
    k4.markdown(f"<div class='kpi-card'><div class='kpi-label'>Rejected</div><div class='kpi-val'>{len(rejc)}</div></div>", unsafe_allow_html=True)
    fc = st.radio("Queue Filter", ["PENDING", "APPROVED", "REJECTED", "ALL"], horizontal=True)
    if all_l:
        df_a = pd.DataFrame(all_l).drop(columns=["selfie_image_path"], errors="ignore")
        st.download_button("Export Audit Log (CSV)", df_a.to_csv(index=False).encode("utf-8"), "kyc_audit.csv", "text/csv")
    fl = get_logs(fc)
    if not fl: st.info(f"No tickets in {fc} status.")
    for item in fl:
        with st.expander(f"Ticket #{item['log_id']} | {item['user_name']} ({item['user_id']}) | AI: {item['ai_decision']} ({item['cosine_score']:.4f}) | {item['officer_status']}", expanded=(item["officer_status"]=="PENDING")):
            c1, c2, c3 = st.columns([1, 1, 1.4])
            ur = get_user(item["user_id"])
            if ur and ur["ref_image_path"] and os.path.exists(ur["ref_image_path"]): c1.image(Image.open(ur["ref_image_path"]), caption="Reference", width="stretch")
            if item["selfie_image_path"] and os.path.exists(item["selfie_image_path"]): c2.image(Image.open(item["selfie_image_path"]), caption="Selfie", width="stretch")
            with c3:
                st.write(f"**Time:** {item['created_at']} | **Score:** `{item['cosine_score']:.4f}`")
                nv = st.text_input("Officer Note", value=item["officer_note"] or "", key=f"n_{item['log_id']}")
                b1, b2 = st.columns(2)
                if b1.button("Approve", key=f"a_{item['log_id']}", type="primary", width="stretch"):
                    update_officer_decision(item["log_id"], "APPROVED", nv); st.rerun()
                if b2.button("Reject", key=f"r_{item['log_id']}", width="stretch"):
                    update_officer_decision(item["log_id"], "REJECTED", nv); st.rerun()

elif view == nav[3]:
    st.subheader("Threshold & Fairness Lab (False Accepts vs. False Rejects)")
    st.caption("Evaluates all photo pairs inside sample_data/<person_name>/. Move sidebar sliders to test cutoffs live.")
    if st.button("Run / Refresh Dataset Evaluation", type="primary"):
        embs, skip = [], []
        if os.path.exists(SAMPLE_DATA_DIR):
            for pn in sorted(os.listdir(SAMPLE_DATA_DIR)):
                pd_dir = os.path.join(SAMPLE_DATA_DIR, pn)
                if not os.path.isdir(pd_dir): continue
                for ip in sorted(glob.glob(os.path.join(pd_dir, "*.*"))):
                    if not ip.lower().endswith((".jpg", ".jpeg", ".png")): continue
                    ib = cv2.imread(ip)
                    if ib is None: continue
                    e, _, _, m = engine.process_image(ib)
                    if e is not None: embs.append((pn, os.path.basename(ip), e))
                    else: skip.append(f"{pn}/{os.path.basename(ip)}: {m}")
        if len(embs) < 4:
            st.warning("Add 4+ person folders inside D:\\KYC_Face_Project\\sample_data\\ with 2+ photos each.")
        else:
            pairs = []
            for i in range(len(embs)):
                for j in range(i+1, len(embs)):
                    p1, f1, e1 = embs[i]; p2, f2, e2 = embs[j]
                    cs, l2, _, _ = engine.compare(e1, e2, high_thresh, low_thresh)
                    pairs.append({"person_1": p1, "file_1": f1, "person_2": p2, "file_2": f2, "same_person": (p1==p2), "cosine_score": cs, "l2_distance": l2})
            st.session_state["lab_pairs"] = pd.DataFrame(pairs)
            st.session_state["lab_skip"] = skip

    if "lab_pairs" in st.session_state:
        dfp = st.session_state["lab_pairs"]
        gen = dfp[dfp["same_person"] == True]; imp = dfp[dfp["same_person"] == False]
        fa = int((imp["cosine_score"] >= high_thresh).sum())
        fr = int((gen["cosine_score"] < low_thresh).sum())
        rev = int(((dfp["cosine_score"] >= low_thresh) & (dfp["cosine_score"] < high_thresh)).sum())
        far = (fa / len(imp) * 100) if len(imp) else 0.0
        frr = (fr / len(gen) * 100) if len(gen) else 0.0
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(f"<div class='kpi-card'><div class='kpi-label'>Pairs Tested</div><div class='kpi-val'>{len(dfp)}</div><div class='kpi-sub'>{len(gen)} Same / {len(imp)} Diff</div></div>", unsafe_allow_html=True)
        k2.markdown(f"<div class='kpi-card'><div class='kpi-label'>False Accept Rate</div><div class='kpi-val'>{far:.1f}%</div><div class='kpi-sub'>{fa} wrong accepts</div></div>", unsafe_allow_html=True)
        k3.markdown(f"<div class='kpi-card'><div class='kpi-label'>False Reject Rate</div><div class='kpi-val'>{frr:.1f}%</div><div class='kpi-sub'>{fr} real rejects</div></div>", unsafe_allow_html=True)
        k4.markdown(f"<div class='kpi-card'><div class='kpi-label'>Human Review Band</div><div class='kpi-val'>{rev}</div><div class='kpi-sub'>Routed to officer</div></div>", unsafe_allow_html=True)

        sw = []
        for t in [round(x*0.02, 2) for x in range(5, 40)]:
            fac = int((imp["cosine_score"] >= t).sum()); frc = int((gen["cosine_score"] < t).sum())
            sw.append({"Threshold": t, "FAR (%)": round(fac/len(imp)*100, 2) if len(imp) else 0, "FRR (%)": round(frc/len(gen)*100, 2) if len(gen) else 0})
        dfs = pd.DataFrame(sw)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.hist(imp["cosine_score"], bins=14, alpha=0.65, color="#EF4444", label="Different People")
        ax1.hist(gen["cosine_score"], bins=14, alpha=0.65, color="#10B981", label="Same Person")
        ax1.axvline(low_thresh, color="#D97706", linestyle="--", label="Low Cutoff")
        ax1.axvline(high_thresh, color="#0F766E", label="High Cutoff")
        ax1.set_title("Score Distribution"); ax1.legend()
        ax2.plot(dfs["Threshold"], dfs["FAR (%)"], color="#EF4444", label="FAR % (Security Risk)")
        ax2.plot(dfs["Threshold"], dfs["FRR (%)"], color="#0F766E", label="FRR % (User Friction)")
        ax2.axvline(high_thresh, color="#0F172A", linestyle=":", label="Active High")
        ax2.set_title("FAR vs. FRR Trade-Off"); ax2.legend()
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)

        st.markdown("#### Per-Subject Fairness Breakdown (Who Gets Hurt?)")
        srows = [{"Subject": pid, "Pairs": len(g), "Mean Score": round(g["cosine_score"].mean(), 4),
                  "Min Score": round(g["cosine_score"].min(), 4), "False Rejects": int((g["cosine_score"] < low_thresh).sum())}
                 for pid, g in gen.groupby("person_1")]
        if srows: st.dataframe(pd.DataFrame(srows), width="stretch", hide_index=True)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        dfs.to_csv(os.path.join(RESULTS_DIR, "threshold_summary.csv"), index=False)

elif view == nav[4]:
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Enrolled Profiles")
            for u in list_users():
                r1, r2 = st.columns([4, 1])
                r1.write(f"**{u[1]}** (`{u[0]}`) - Tag: `{u[3]}`")
                if r2.button("Delete", key=f"d_{u[0]}"): delete_user(u[0]); st.rerun()
        with st.container(border=True):
            st.subheader("Pre-Submission Privacy Purge")
            cp = st.checkbox("Confirm permanent deletion of all local test photos and database records.")
            if st.button("Purge All Local Test Photos & Database", type="primary", disabled=not cp):
                purge_all_data(); st.success("All test data wiped clean."); st.rerun()
    with c2:
        with st.container(border=True):
            st.subheader("Scope Boundaries & Left-Out Features")
            st.markdown("- **Liveness Detection:** Left out per challenge scope; would run prior to SFace in production.\n"
                        "- **Real NIC OCR:** Excluded to prevent storing sensitive identity documents.\n"
                        "- **Auto-Approval:** Blocked; all checks queue for human Compliance Officer sign-off.")

