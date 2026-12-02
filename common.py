import base64
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageChops
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent
LOGO_PATH = BASE_DIR / "i3LUniversity.png"
HEADER_IMAGE_PATHS = (
    BASE_DIR / "SHL.png",
    BASE_DIR / "BT v1.png",
)
LOGO_HEIGHT_PX = 140  # display height of the i3L logo
HEADER_GAP_PX = 3  # vertical space between the logo and the two images
HEADER_IMAGE_HEIGHT_PX = 200  # display height of the two images (smaller number = smaller images)
HEADER_ROW_GAP_PX = 64  # horizontal space between the two images


def setup_page(page_title, heading, logo_scale=1.0):
    st.set_page_config(
        page_title=page_title,
        layout="wide",
        initial_sidebar_state="auto",
    )
    render_header(heading, logo_scale)


def trim_border(img, tolerance=10):
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        mask = rgba.getchannel("A").point(lambda a: 255 if a > tolerance else 0)
        bbox = mask.getbbox()
        if bbox:
            rgba = rgba.crop(bbox)
        img = rgba
    rgb_view = img.convert("RGB")
    background = Image.new("RGB", rgb_view.size, rgb_view.getpixel((0, 0)))
    diff = ImageChops.difference(rgb_view, background).convert("L")
    bbox = diff.point(lambda v: 255 if v > tolerance else 0).getbbox()
    if bbox:
        return img.crop(bbox)
    return img


def image_to_base64(path):
    img = trim_border(Image.open(path))
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def img_tag(path, height_px):
    data = image_to_base64(path)
    return (
        f"<img src='data:image/png;base64,{data}' "
        f"style='height:{height_px}px; width:auto; max-width:100%; object-fit:contain;'>"
    )


def render_header(heading, logo_scale=1.0):
    logo_html = ""
    if LOGO_PATH.exists():
        logo_html = img_tag(LOGO_PATH, round(LOGO_HEIGHT_PX * logo_scale))

    row_html = ""
    for path in HEADER_IMAGE_PATHS:
        if path.exists():
            row_html += img_tag(path, round(HEADER_IMAGE_HEIGHT_PX * logo_scale))

    row_gap_px = round(HEADER_ROW_GAP_PX * logo_scale)

    st.markdown(
        f"""
        <div style='display:flex; flex-direction:column; align-items:center; gap:{HEADER_GAP_PX}px;'>
            <div style='display:flex; justify-content:center;'>{logo_html}</div>
            <div style='display:flex; flex-wrap:wrap; justify-content:center; align-items:center; gap:{row_gap_px}px;'>
                {row_html}
            </div>
        </div>
        <h1 style='text-align:center;'>{heading}</h1>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(path):
    return YOLO(str(path))


def get_model(path):
    if not path.exists():
        st.error(f"Model file not found: {path.name}. Upload it to the repo root.")
        return None
    return load_model(path)


def read_image(uploaded_file):
    return Image.open(uploaded_file).convert("RGB")


def plot_result(result, show_labels=True, line_width=None):
    plotted_bgr = result.plot(labels=show_labels, conf=show_labels, line_width=line_width)
    return plotted_bgr[:, :, ::-1].copy()


def get_boxes(result):
    if result.boxes is not None:
        return result.boxes
    return getattr(result, "obb", None)


def count_per_class(result):
    boxes = get_boxes(result)
    if boxes is None:
        return pd.DataFrame()
    names = result.names
    counts = {}
    for cls_id in boxes.cls.tolist():
        name = names[int(cls_id)]
        if name in counts:
            counts[name] += 1
        else:
            counts[name] = 1
    rows = []
    for name in sorted(counts):
        rows.append({"Class": name, "Count": counts[name]})
    return pd.DataFrame(rows)


def show_side_by_side(original, detected):
    col1, col2 = st.columns(2)
    col1.image(original, caption="Original", width="stretch")
    col2.image(detected, caption="Detected", width="stretch")
