"""
سامانه تشخیص پلاک خودرو
ظاهر مشکی-طلایی · انتخاب محدوده پلاک · مدل CRNN تخصصی
"""

import re
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
import onnxruntime as ort
import requests

try:
    from streamlit_cropper import st_cropper
    HAS_CROPPER = True
except ImportError:
    HAS_CROPPER = False

MODEL_URL = "https://huggingface.co/Dibachain/Platrix/resolve/main/ocr_crnn.onnx"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "ocr_crnn.onnx"

LABELS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "ا", "ب", "ت", "ث", "ج", "ح", "د", "ز", "س", "ش",
    "ص", "ط", "ع", "ق", "ل", "م", "ن", "ه", "و", "پ",
    "ژ", "ی",
]
BLANK = len(LABELS)
IH, IW = 32, 128
FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
EN = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


@st.cache_resource(show_spinner=False)
def load_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        with st.spinner("دانلود مدل تخصصی پلاک..."):
            r = requests.get(MODEL_URL, timeout=180, stream=True)
            r.raise_for_status()
            with open(MODEL_PATH, "wb") as f:
                for c in r.iter_content(8192):
                    if c:
                        f.write(c)
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(MODEL_PATH), sess_options=opt, providers=["CPUExecutionProvider"])


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def prep_crnn(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    h, w = g.shape[:2]
    if h < 40:
        s = 40.0 / h
        g = cv2.resize(g, (max(int(w * s), 1), 40), interpolation=cv2.INTER_CUBIC)
    g = cv2.bilateralFilter(g, 5, 45, 45)
    g = _CLAHE.apply(g)
    b = cv2.GaussianBlur(g, (0, 0), 1.0)
    g = cv2.addWeighted(g, 1.4, b, -0.4, 0)
    return cv2.resize(g, (IW, IH), interpolation=cv2.INTER_AREA)


def ctc_decode(logits):
    if logits.ndim == 3:
        logits = logits[0]
    x = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(x) / np.exp(x).sum(axis=1, keepdims=True)
    ids = p.argmax(axis=1)
    chars, confs, prev = [], [], -1
    for t, i in enumerate(ids):
        i = int(i)
        if i != BLANK and i != prev and i < len(LABELS):
            chars.append(LABELS[i])
            confs.append(float(p[t, i]))
        prev = i
    return "".join(chars), (float(np.mean(confs)) if confs else 0.0)


def to_fa(s):
    return s.translate(FA)


def format_plate(raw):
    cleaned = re.sub(r"[^0-9اآبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]", "", raw).translate(EN)
    if len(cleaned) >= 8:
        m = re.match(r"^(\d{2})([ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی])(\d{3})(\d{2})$", cleaned[:8])
        if m:
            a, letter, b, reg = m.groups()
            return f"{to_fa(a)} {letter} {to_fa(b)} | {to_fa(reg)}"
    if len(cleaned) == 8:
        return f"{to_fa(cleaned[:2])} {cleaned[2]} {to_fa(cleaned[3:6])} | {to_fa(cleaned[6:])}"
    return None


def run_ocr(session, pil_img):
    rgb = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    tensor = prep_crnn(bgr)
    x = (tensor.astype("float32") / 255.0).reshape(1, 1, IH, IW)
    name = session.get_inputs()[0].name
    logits = session.run(None, {name: x})[0]
    text, conf = ctc_decode(logits)
    return text, conf, tensor


def recognize(session, crop_img):
    text, conf, tensor = run_ocr(session, crop_img)
    method = "استاندارد"
    plate = format_plate(text)

    if plate is None or conf < 0.85:
        alt = ImageOps.autocontrast(crop_img.convert("L")).convert("RGB")
        t2, c2, ten2 = run_ocr(session, alt)
        if c2 > conf or format_plate(t2) is not None:
            text, conf, tensor = t2, c2, ten2
            method = "بهبود کنتراست"
            plate = format_plate(text)

    if plate is None or conf < 0.80:
        w, h = crop_img.size
        m = 0.05
        zoomed = crop_img.crop((int(w * m), int(h * m), int(w * (1 - m)), int(h * (1 - m))))
        if zoomed.size[0] > 10 and zoomed.size[1] > 5:
            t3, c3, ten3 = run_ocr(session, zoomed)
            if c3 > conf or format_plate(t3) is not None:
                text, conf, tensor = t3, c3, ten3
                method = "زوم مرکز"
                plate = format_plate(text)

    if plate is None:
        plate = to_fa(text) if text else "—"
        ok = False
    else:
        ok = conf >= 0.82

    return {
        "plate": plate,
        "raw": text,
        "conf": conf,
        "ok": ok,
        "method": method,
        "crop": crop_img,
        "tensor": Image.fromarray(tensor),
    }


def inject_css():
    st.markdown(
        '<link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800&display=swap" rel="stylesheet">',
        unsafe_allow_html=True,
    )
    st.markdown("""
<style>
html, body, .stApp, [class*="css"], .stMarkdown, .stText,
.stButton, .stSelectbox, .stCheckbox, .stSlider, .stFileUploader,
label, p, h1, h2, h3, h4, div, span, input, textarea {
    font-family: Vazirmatn, Tahoma, sans-serif !important;
}
.stApp {
    direction: rtl;
    text-align: right;
    background: radial-gradient(circle at 12% 0, #292112 0, transparent 30%), #080d16;
    color: #f7f3e9;
}
[data-testid="stHeader"] {
    background: transparent;
    border-bottom: 1px solid #ffffff14;
}
[data-testid="stToolbar"] { right: auto; left: 1rem; }

.stButton > button {
    background: linear-gradient(110deg, #b88c43, #f3d99b) !important;
    color: #17120a !important;
    border: none !important;
    border-radius: 11px !important;
    font-weight: 700 !important;
    padding: 0.65rem 1.4rem !important;
    box-shadow: 0 8px 24px rgba(184, 140, 67, 0.25);
}
.stButton > button:hover {
    filter: brightness(1.05);
}
[data-testid="stFileUploader"] {
    border: 1px dashed #d9b66f88;
    border-radius: 15px;
    background: #d9b66f08;
    padding: 1rem;
}

.hero {
    text-align: center;
    margin: 0.5rem 0 1.5rem 0;
}
.eyebrow {
    color: #d9b66f;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
}
.hero h1 {
    font-size: clamp(26px, 4vw, 38px);
    margin: 8px 0;
    font-weight: 800;
    color: #f7f3e9;
}
.hero h1 span { color: #f4dfa9; }
.hero p {
    color: #aab4c2;
    font-size: 13px;
    line-height: 2;
    margin: 0;
}

.card {
    background: linear-gradient(145deg, #152133, #0e1724);
    border: 1px solid #d9b66f38;
    border-radius: 21px;
    padding: 1.4rem 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 20px 60px #0004;
}
.card h2 {
    font-size: 17px;
    margin: 0 0 6px 0;
    color: #f7f3e9;
}
.card .hint {
    font-size: 12px;
    color: #aab4c2;
    line-height: 1.9;
    margin: 0 0 1rem 0;
}

.plate-box {
    background: #080e18;
    border: 1px solid #d9b66f88;
    border-radius: 14px;
    padding: 1.3rem 1rem;
    text-align: center;
    margin: 0.8rem 0;
}
.plate-box .tag {
    font-size: 11px;
    color: #aab4c2;
    margin-bottom: 8px;
}
.plate-box .val {
    font-size: 26px;
    font-weight: 800;
    color: #f4dfa9;
    letter-spacing: 2px;
    direction: rtl;
    word-break: break-word;
}

.metric {
    background: #0a1018;
    border: 1px solid #394353;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.55rem;
}
.metric .k { font-size: 11px; color: #aab4c2; }
.metric .v { font-size: 1.05rem; font-weight: 700; color: #f7f3e9; }
.metric.ok .v { color: #4ade80; }
.metric.warn .v { color: #fbbf24; }
.metric.bad .v { color: #f87171; }

.feature-row {
    display: flex;
    gap: 12px;
    padding: 12px 0;
    border-bottom: 1px solid #ffffff12;
}
.feature-row:last-child { border: 0; }
.ico {
    width: 35px; height: 35px;
    flex-shrink: 0;
    border-radius: 11px;
    background: #d9b66f18;
    color: #d9b66f;
    display: grid;
    place-items: center;
    font-size: 14px;
}
.feature-row b { display: block; font-size: 13px; color: #f7f3e9; }
.feature-row span { display: block; color: #aab4c2; font-size: 11px; line-height: 1.8; margin-top: 3px; }

.note {
    margin-top: 12px;
    border: 1px solid #d9b66f30;
    background: #d9b66f0b;
    padding: 12px 14px;
    border-radius: 12px;
    color: #d7c69f;
    font-size: 11px;
    line-height: 2;
}
.brand-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1rem;
}
.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 800;
    font-size: 15px;
}
.logo {
    width: 40px; height: 40px;
    border: 1px solid #d9b66f;
    border-radius: 12px;
    display: grid;
    place-items: center;
    color: #d9b66f;
    font-size: 20px;
}
.tag-pill {
    font-size: 11px;
    color: #f4dfa9;
    border: 1px solid #d9b66f55;
    border-radius: 30px;
    padding: 6px 12px;
}
</style>
""", unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="سامانه تشخیص پلاک خودرو",
        page_icon="⌁",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()

    st.markdown("""
        <div class="brand-bar">
            <div class="brand"><div class="logo">⌁</div>سامانه تشخیص پلاک خودرو</div>
            <div class="tag-pill">مدل CRNN تخصصی · ONNX</div>
        </div>
        <div class="hero">
            <div class="eyebrow">VEHICLE PLATE RECOGNITION</div>
            <h1>تشخیص و خواندن <span>پلاک خودرو</span></h1>
            <p>تصویر را بارگذاری کنید، محدوده پلاک را انتخاب کنید و با مدل تخصصی بخوانید.</p>
        </div>
    """, unsafe_allow_html=True)

    try:
        session = load_model()
    except Exception as e:
        st.error(f"خطا در بارگذاری مدل: {e}")
        st.stop()

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### ۱. بارگذاری تصویر")
        st.caption("تصویر واضح و روبه‌روی پلاک نتیجه بهتری می‌دهد.")

        uploaded = st.file_uploader(
            "انتخاب تصویر",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

        crop_img = None

        if uploaded is not None:
            original = Image.open(uploaded).convert("RGB")
            # محدود کردن سایز برای UI
            max_side = 900
            w, h = original.size
            if max(w, h) > max_side:
                r = max_side / max(w, h)
                original = original.resize((int(w * r), int(h * r)), Image.Resampling.LANCZOS)

            st.markdown("### ۲. انتخاب محدوده پلاک")
            st.caption("کادر را روی پلاک بکشید / تنظیم کنید تا فقط خود پلاک داخل باشد.")

            if HAS_CROPPER:
                crop_img = st_cropper(
                    original,
                    realtime_update=True,
                    box_color="#d9b66f",
                    aspect_ratio=None,
                    return_type="image",
                )
            else:
                st.warning("برای انتخاب دقیق‌تر: pip install streamlit-cropper")
                c1, c2 = st.columns(2)
                with c1:
                    x = st.slider("افقی ٪", 0, 80, 10)
                    y = st.slider("عمودی ٪", 0, 80, 25)
                with c2:
                    ww = st.slider("عرض ٪", 20, 100, 80)
                    hh = st.slider("ارتفاع ٪", 15, 100, 35)
                preview = original.copy()
                draw = ImageDraw.Draw(preview)
                W, H = preview.size
                L = int(W * x / 100)
                T = int(H * y / 100)
                R = int(L + W * ww / 100)
                B = int(T + H * hh / 100)
                for i in range(3):
                    draw.rectangle([L - i, T - i, R + i, B + i], outline="#d9b66f")
                st.image(preview, use_container_width=True)
                crop_img = original.crop((L, T, R, B))

            st.session_state["crop"] = crop_img

        b1, b2 = st.columns([2, 1])
        with b1:
            go = st.button("۳. خواندن پلاک انتخاب‌شده", use_container_width=True, disabled=uploaded is None)
        with b2:
            if st.button("پاک کردن", use_container_width=True):
                st.session_state.pop("result", None)
                st.session_state.pop("crop", None)
                st.rerun()

        st.markdown(
            '<div class="note">پس از انتخاب تصویر، کادر طلایی را دقیقاً دور پلاک بکشید، سپس دکمه خواندن را بزنید. '
            "مدل CRNN کل پلاک را یکجا می‌خواند و برای پلاک ایرانی آموزش دیده است.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if go and uploaded is not None:
            crop = st.session_state.get("crop")
            if crop is None or crop.size[0] < 10:
                st.warning("محدوده پلاک را انتخاب کنید.")
            else:
                with st.spinner("در حال خواندن پلاک با مدل تخصصی..."):
                    st.session_state["result"] = recognize(session, crop)

        if "result" in st.session_state:
            r = st.session_state["result"]
            conf = r["conf"] * 100
            cls = "ok" if conf >= 82 else ("warn" if conf >= 55 else "bad")
            status = "موفق" if r["ok"] else "نیاز به بررسی"

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(f"""
                <div class="plate-box">
                    <div class="tag">متن استخراج‌شده</div>
                    <div class="val">{r['plate']}</div>
                </div>
                <div class="metric {cls}">
                    <div class="k">اطمینان مدل</div>
                    <div class="v">{conf:.1f}٪</div>
                </div>
                <div class="metric {cls}">
                    <div class="k">وضعیت</div>
                    <div class="v">{status}</div>
                </div>
                <div class="metric">
                    <div class="k">روش پردازش</div>
                    <div class="v">{r['method']}</div>
                </div>
            """, unsafe_allow_html=True)

            edit = st.text_input("اصلاح دستی (در صورت نیاز)", value=r["plate"])
            if st.button("اعمال اصلاح"):
                st.session_state["result"]["plate"] = edit
                st.rerun()

            g1, g2 = st.columns(2)
            with g1:
                st.caption("ناحیه انتخاب‌شده")
                st.image(r["crop"], use_container_width=True)
            with g2:
                st.caption("ورودی مدل ۱۲۸×۳۲")
                st.image(r["tensor"], use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### قابلیت‌ها")
        st.caption("ترکیب رابط حرفه‌ای و مدل تخصصی پلاک ایران")
        st.markdown("""
            <div class="feature-row"><div class="ico">▧</div><div>
                <b>انتخاب تصویر</b>
                <span>بارگذاری از رایانه یا موبایل با پیش‌نمایش</span>
            </div></div>
            <div class="feature-row"><div class="ico">⌖</div><div>
                <b>انتخاب محدوده پلاک</b>
                <span>تعیین دستی محل پلاک با کادر تعاملی روی تصویر</span>
            </div></div>
            <div class="feature-row"><div class="ico">Aa</div><div>
                <b>خواندن با مدل CRNN</b>
                <span>مدل ONNX آموزش‌دیده روی پلاک ایرانی — بدون Tesseract عمومی</span>
            </div></div>
            <div class="feature-row"><div class="ico">✓</div><div>
                <b>خروجی استاندارد</b>
                <span>قالب ۱۲ ب ۳۴۵ | ۶۷ به‌همراه درصد اطمینان</span>
            </div></div>
        """, unsafe_allow_html=True)
        st.markdown(
            '<div class="note">نکته: هرچه کادر تنگ‌تر و فقط روی خود پلاک باشد، دقت بالاتر می‌رود. '
            "زاویه صاف و نور کافی هم کمک می‌کند.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
