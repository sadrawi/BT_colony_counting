import math

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from common import BASE_DIR, get_boxes, get_model, read_image, setup_page

COLONY_MODEL_PATH = BASE_DIR / "best_colony.pt"
AI_COLOR = (0, 200, 0)  # RGB, boxes found by the model
LOGO_SCALE = 0.6  # size of the logos compared with the default (smaller number = smaller logos)
IMAGE_WIDTH_RATIO = 0.35  # share of the page width used by the plate image (smaller number = smaller image)

setup_page("i3L Colony Counting", "i3L AI-based Colony Counting", logo_scale=LOGO_SCALE)


def sci_latex(value):
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / (10 ** exponent)
    return f"{mantissa:.2f} \\times 10^{{{exponent}}}"


def boxes_from_result(result):
    out = []
    boxes = get_boxes(result)
    if boxes is None:
        return out
    xyxy = boxes.xyxy.tolist()
    cls_ids = boxes.cls.tolist()
    confs = boxes.conf.tolist()
    for i in range(len(cls_ids)):
        out.append({
            "xyxy": tuple(xyxy[i]),
            "cls": result.names[int(cls_ids[i])],
            "conf": confs[i],
        })
    return out


def draw_boxes(image, boxes):
    arr = np.array(image).copy()
    line_width = max(2, round(max(arr.shape[0], arr.shape[1]) / 500))
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        cv2.rectangle(arr, (int(x1), int(y1)), (int(x2), int(y2)), AI_COLOR, line_width)
    return arr


def show_plate_image(image):
    area = st
    if IMAGE_WIDTH_RATIO < 1:
        side = (1 - IMAGE_WIDTH_RATIO) / 2
        _, area, _ = st.columns([side, IMAGE_WIDTH_RATIO, side])
    area.image(image, width="stretch")


def boxes_table(boxes):
    rows = []
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box["xyxy"]
        rows.append({
            "ID": i + 1,
            "Class": box["cls"],
            "Confidence": round(box["conf"], 3),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
        })
    return pd.DataFrame(rows)


def counts_table(boxes):
    counts = {}
    for box in boxes:
        counts[box["cls"]] = counts.get(box["cls"], 0) + 1
    rows = []
    for name in sorted(counts):
        rows.append({"Class": name, "Count": counts[name]})
    return pd.DataFrame(rows)


def show_results(state, dilution_exp, volume_ml):
    boxes = state["boxes"]
    n_total = len(boxes)

    # st.metric("Total colonies", n_total)
    show_plate_image(draw_boxes(state["image"], boxes))

    if n_total == 0:
        st.info("No colonies detected. Try lowering the confidence threshold and count again.")
        return

    st.dataframe(counts_table(boxes), hide_index=True)

    cfu = n_total * (10 ** dilution_exp) / volume_ml
    st.latex(r"\text{CFU/mL} = \frac{N \times 10^{n}}{V}")
    st.latex(
        rf"\text{{CFU/mL}} = \frac{{{n_total} \times 10^{{{dilution_exp}}}}}{{{volume_ml:g}}} = {sci_latex(cfu)}"
    )

    if n_total < 30 or n_total > 300:
        st.warning(
            "Count is outside the 30–300 countable range, so the CFU/mL estimate is less reliable. "
            "Use a plate from a different dilution if available."
        )

    st.download_button(
        "Download boxes (CSV)",
        boxes_table(boxes).to_csv(index=False).encode(),
        file_name="colony_boxes.csv",
        mime="text/csv",
    )


def colony_app():
    model = get_model(COLONY_MODEL_PATH)
    if model is None:
        return
    if model.task == "classify":
        st.error(f"{COLONY_MODEL_PATH.name} is a classification model. This app needs an object detection model.")
        return

    col_a, col_b = st.columns(2)
    conf = col_a.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, key="colony_conf")
    imgsz = col_b.selectbox("Inference size (px)", (640, 1024, 1280), key="colony_imgsz")

    with st.expander("CFU/mL calculation (optional)"):
        dilution_exp = st.number_input(
            "Dilution exponent $n$ (plated from the $10^{-n}$ dilution)",
            min_value=0,
            max_value=12,
            value=0,
            step=1,
            key="colony_dilution",
        )
        volume_ml = st.number_input(
            "Volume plated $V$ (mL)",
            min_value=0.001,
            value=0.1,
            step=0.05,
            format="%.3f",
            key="colony_volume",
        )

    source_img = st.file_uploader(
        "Choose a plate image...",
        type=("jpg", "jpeg", "png"),
        key="colony_upload",
    )

    if st.button("Count colonies", key="colony_detect"):
        if source_img is None:
            st.warning("Please upload an image first.")
        else:
            img = read_image(source_img)
            result = model.predict(img, conf=conf, imgsz=imgsz, max_det=1000)[0]
            st.session_state["colony_state"] = {
                "image": img,
                "boxes": boxes_from_result(result),
            }

    state = st.session_state.get("colony_state")
    if state is not None:
        show_results(state, dilution_exp, volume_ml)


colony_app()
