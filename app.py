import os
import av
import cv2
import json
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode, RTCConfiguration

import mediapipe as mp

# --- NEW: ONNX Runtime for BiSeNet (optional) ---
try:
    import onnxruntime as ort
    HAS_ORT = True
except Exception:
    HAS_ORT = False

st.set_page_config(page_title="Test Streamlit: Forme du visage + masque", layout="wide")
st.title("💇 Démo Streamlit — Forme du visage + masque (BiSeNet optionnel)")
st.caption("• MediaPipe Face Mesh → forme du visage (heuristique). • BiSeNet ONNX (si présent) → masque cheveux. Sinon fallback Selfie Segmentation (personne).")

# ---- MediaPipe initializations ----
mp_face_mesh = mp.solutions.face_mesh
mp_selfie_seg = mp.solutions.selfie_segmentation
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Landmarks indices we use (MediaPipe Face Mesh indices)
IDX = {
    "chin": 152,
    "forehead": 10,
    "left_zyg": 93,
    "right_zyg": 323,
    "left_jaw": 234,
    "right_jaw": 454,
    "left_temples": 127,
    "right_temples": 356
}

def dist(a, b):
    return float(np.hypot(a[0]-b[0], a[1]-b[1]))

def face_shape_from_landmarks(landmarks_xy):
    """
    Heuristique simple basée sur les coordonnées 2D normalisées.
    Retourne (shape_label, features_dict).
    """
    pts = {k: landmarks_xy[v] for k, v in IDX.items()}

    length = dist(pts["forehead"], pts["chin"])
    width_cheek = dist(pts["left_zyg"], pts["right_zyg"])
    width_jaw = dist(pts["left_jaw"], pts["right_jaw"])
    width_temples = dist(pts["left_temples"], pts["right_temples"])

    ratios = {
        "cheek_to_length": width_cheek / (length + 1e-6),
        "jaw_to_cheek": width_jaw / (width_cheek + 1e-6),
        "temples_to_cheek": width_temples / (width_cheek + 1e-6),
    }

    cheek_len = ratios["cheek_to_length"]
    jaw_cheek = ratios["jaw_to_cheek"]
    temp_cheek = ratios["temples_to_cheek"]

    shape = "oval"
    # Bins grossiers pour démo; à ajuster si besoin
    if cheek_len > 0.95:
        shape = "round"
    if cheek_len <= 0.80:
        shape = "oblong"
    if (jaw_cheek > 0.98) and (temp_cheek > 0.98) and (0.80 <= cheek_len <= 0.95):
        shape = "square"
    if (jaw_cheek < 0.92) and (temp_cheek <= 0.98) and (0.80 <= cheek_len <= 0.95):
        shape = "heart" if temp_cheek < 0.94 else "diamond"

    return shape, ratios

# -------- BiSeNet ONNX helper (optional) --------
class BiseNetHairONNX:
    """
    Minimal ONNX runner for a face-parsing BiSeNet model (e.g., trained on CelebAMask-HQ).
    Assumptions (adapt if your model differs):
      - input: NCHW float32, RGB, resized to 512x512, normalized to [-1, 1] (x-0.5)/0.5
      - output: (1, C, H, W) logits; hair class id = 13 (commonly used in CelebAMask-HQ)
    """
    def __init__(self, onnx_path: str, input_size: int = 512, hair_class_id: int = 13):
        assert HAS_ORT, "onnxruntime is not available"
        self.path = onnx_path
        self.input_size = input_size
        self.hair_id = hair_class_id
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = max(1, os.cpu_count() // 2)
        self.session = ort.InferenceSession(self.path, sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, frame_bgr):
        # Resize -> RGB -> normalize to [-1, 1] -> NCHW float32
        img = cv2.resize(frame_bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32)
        return img

    def infer_hair_mask(self, frame_bgr, out_h, out_w):
        inp = self.preprocess(frame_bgr)
        logits = self.session.run([self.output_name], {self.input_name: inp})[0]  # shape (1, C, H, W)
        if logits.ndim == 3:
            # Some exports return (C,H,W)
            logits = logits[None, ...]
        pred = np.argmax(logits, axis=1)[0].astype(np.uint8)  # (H, W)
        hair = (pred == self.hair_id).astype(np.float32)
        # Smooth + resize back to frame
        hair = cv2.GaussianBlur(hair, (5, 5), 0)
        hair = cv2.resize(hair, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        # clamp 0..1
        hair = np.clip(hair, 0.0, 1.0)
        return hair

class Transformer(VideoTransformerBase):
    def __init__(self):
        # Face landmarks
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Segmentation fallback (person)
        self.seg = mp_selfie_seg.SelfieSegmentation(model_selection=1)

        # Try loading BiSeNet ONNX (optional)
        self.use_bisenet = False
        self.bisenet = None
        onnx_path = os.environ.get("BISENET_ONNX_PATH", "models/bisenet_faceparsing.onnx")
        if HAS_ORT and os.path.isfile(onnx_path):
            try:
                # Common hair class id for CelebAMask-HQ-based face parsing is 13
                self.bisenet = BiseNetHairONNX(onnx_path, input_size=512, hair_class_id=13)
                self.use_bisenet = True
            except Exception as e:
                print(f"[BiSeNet] Load failed ({e}), using fallback SelfieSegmentation.")
                self.use_bisenet = False

        self.last_shape = "oval"

    def _overlay_mask(self, frame_bgr, mask_prob, alpha=0.35, color=(0, 0, 255)):
        """Overlay semi-transparent color where mask>threshold."""
        h, w = mask_prob.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)
        colored[:] = color  # BGR
        mask_8 = (mask_prob * 255).astype(np.uint8)
        mask_8 = cv2.GaussianBlur(mask_8, (9, 9), 0)
        overlay = frame_bgr.copy()
        overlay[mask_8 > 128] = cv2.addWeighted(
            frame_bgr[mask_8 > 128], 1 - alpha, colored[mask_8 > 128], alpha, 0
        )
        return overlay

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        h, w, _ = img.shape

        # ---- Face Mesh ----
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_res = self.face_mesh.process(img_rgb)

        shape_label = self.last_shape
        if face_res.multi_face_landmarks:
            lms = face_res.multi_face_landmarks[0]
            pts = np.array([(lm.x*w, lm.y*h) for lm in lms.landmark], dtype=np.float32)
            shape_label, feats = face_shape_from_landmarks(pts)

            # Draw mesh contours (optional, visual aid)
            mp_drawing.draw_landmarks(
                image=img,
                landmark_list=lms,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style(),
            )
            self.last_shape = shape_label

        # ---- Hair mask (BiSeNet if available, else fallback person mask) ----
        if self.use_bisenet and self.bisenet is not None:
            try:
                hair_mask = self.bisenet.infer_hair_mask(img, h, w)  # float 0..1, hair-only
                img_over = self._overlay_mask(img, hair_mask, alpha=0.35, color=(255, 0, 0))  # blue overlay
                mask_label = "cheveux (BiSeNet)"
            except Exception as e:
                # Fallback on failure
                seg_res = self.seg.process(img_rgb)
                mask = seg_res.segmentation_mask  # float [0..1], person vs bg
                img_over = self._overlay_mask(img, mask, alpha=0.35, color=(0, 0, 255))
                mask_label = "personne (fallback)"
        else:
            seg_res = self.seg.process(img_rgb)
            mask = seg_res.segmentation_mask  # float [0..1], person vs bg
            img_over = self._overlay_mask(img, mask, alpha=0.35, color=(0, 0, 255))
            mask_label = "personne (placeholder)"

        # ---- Caption ----
        cv2.rectangle(img_over, (10, 10), (520, 90), (0, 0, 0), thickness=-1)
        txt = f"Forme: {shape_label}  |  Masque: {mask_label}"
        cv2.putText(img_over, txt, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

        return av.VideoFrame.from_ndarray(img_over, format="bgr24")


st.info("**Mode live** via WebRTC. Si la caméra ne s'affiche pas, essaye un autre navigateur ou accepte les permissions.")

rtc_config = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

webrtc_streamer(
    key="live-shape-mask",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=rtc_config,
    media_stream_constraints={"video": True, "audio": False},
    video_transformer_factory=Transformer,
)

st.markdown("---")
st.subheader("ℹ️ Notes")
st.markdown(
"""
- **Forme du visage** : heuristique basique à partir de **MediaPipe Face Mesh** (468 points). À ajuster avec un petit jeu annoté si besoin.
- **Masque** :
  - Si `models/bisenet_faceparsing.onnx` est présent **et** `onnxruntime` installé → **masque cheveux (BiSeNet)**.
  - Sinon → **Selfie Segmentation** (masque personne) comme **fallback** pour tester le flux.
- **Cheveux class id** : par défaut `13` (usage courant pour CelebAMask-HQ). Change `hair_class_id` si ton export diffère.
- **Étapes suivantes** : ajouter un **catalogue de styles** + un **scoring auto** (sans menus) pour proposer directement des coupes adaptées à la **forme** détectée.
"""
)
