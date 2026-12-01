import math
import statistics

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from common import BASE_DIR, get_boxes, get_model, read_image, setup_page

COLONY_MODEL_PATH = BASE_DIR / "best_colony.pt"
AI_COLOR = (0, 200, 0)  # RGB, boxes found by the model
MANUAL_COLOR = (255, 0, 255)  # RGB, boxes added by the user
MIN_DRAG_PX = 5  # drags shorter than this count as a single click
MAX_HISTORY = 50
MODE_ADD = "Add colony"
MODE_REMOVE = "Remove colony"

setup_page("i3L Colony Counting", "i3L AI-based Colony Counting")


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
            "source": "AI",
        })
    return out


def draw_boxes(image, boxes):
    arr = np.array(image).copy()
    line_width = max(2, round(max(arr.shape[0], arr.shape[1]) / 500))
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        color = AI_COLOR if box["source"] == "AI" else MANUAL_COLOR
        cv2.rectangle(arr, (int(x1), int(y1)), (int(x2), int(y2)), color, line_width)
    return arr


def typical_size(boxes, image):
    if boxes:
        widths = []
        heights = []
        for box in boxes:
            x1, y1, x2, y2 = box["xyxy"]
            widths.append(x2 - x1)
            heights.append(y2 - y1)
        return statistics.median(widths), statistics.median(heights)
    side = max(image.width, image.height) * 0.02
    return side, side


def push_history(state):
    history = state["history"]
    history.append([dict(box) for box in state["boxes"]])
    if len(history) > MAX_HISTORY:
        history.pop(0)


def add_box(state, x1, y1, x2, y2, cls_name):
    push_history(state)
    state["boxes"].append({
        "xyxy": (x1, y1, x2, y2),
        "cls": cls_name,
        "conf": math.nan,
        "source": "Manual",
    })


def remove_box_at(state, x, y):
    boxes = state["boxes"]
    best_index = None
    best_area = None
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box["xyxy"]
        if x1 <= x <= x2 and y1 <= y <= y2:
            area = (x2 - x1) * (y2 - y1)
            if best_area is None or area < best_area:
                best_index = i
                best_area = area

    if best_index is None:
        w, h = typical_size(boxes, state["image"])
        radius = max(w, h)
        best_dist = None
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box["xyxy"]
            dist = math.hypot((x1 + x2) / 2 - x, (y1 + y2) / 2 - y)
            if dist <= radius and (best_dist is None or dist < best_dist):
                best_index = i
                best_dist = dist

    if best_index is not None:
        push_history(state)
        boxes.pop(best_index)


def handle_click(state, value, mode, cls_name):
    image = state["image"]
    sx = image.width / value.get("width", image.width)
    sy = image.height / value.get("height", image.height)

    if "x1" in value:
        x1 = min(value["x1"], value["x2"]) * sx
        x2 = max(value["x1"], value["x2"]) * sx
        y1 = min(value["y1"], value["y2"]) * sy
        y2 = max(value["y1"], value["y2"]) * sy
    else:
        x1 = x2 = value["x"] * sx
        y1 = y2 = value["y"] * sy

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    if mode == MODE_REMOVE:
        remove_box_at(state, cx, cy)
        return

    is_drag = (x2 - x1) >= MIN_DRAG_PX * sx and (y2 - y1) >= MIN_DRAG_PX * sy
    if not is_drag:
        w, h = typical_size(state["boxes"], image)
        x1 = max(0, cx - w / 2)
        x2 = min(image.width, cx + w / 2)
        y1 = max(0, cy - h / 2)
        y2 = min(image.height, cy + h / 2)
    add_box(state, x1, y1, x2, y2, cls_name)


def boxes_table(boxes):
    rows = []
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box["xyxy"]
        rows.append({
            "ID": i + 1,
            "Class": box["cls"],
            "Source": box["source"],
            "Confidence": None if math.isnan(box["conf"]) else round(box["conf"], 3),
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


def show_editor(state, class_names, dilution_exp, volume_ml):
    boxes = state["boxes"]
    n_ai_start = len(state["ai_boxes"])
    n_ai_kept = sum(1 for box in boxes if box["source"] == "AI")
    n_added = sum(1 for box in boxes if box["source"] == "Manual")
    n_total = len(boxes)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AI detected", n_ai_start)
    m2.metric("Removed", n_ai_start - n_ai_kept)
    m3.metric("Added", n_added)
    m4.metric("Final count", n_total)

    col_mode, col_cls = st.columns(2)
    mode = col_mode.radio("Edit mode", (MODE_ADD, MODE_REMOVE), horizontal=True, key="colony_mode")
    cls_name = class_names[0]
    if len(class_names) > 1:
        cls_name = col_cls.selectbox("Class for added boxes", class_names, key="colony_add_class")

    col_undo, col_reset = st.columns(2)
    if col_undo.button("Undo", disabled=not state["history"], width="stretch"):
        state["boxes"] = state["history"].pop()
        st.rerun()
    if col_reset.button("Reset to AI result", width="stretch"):
        push_history(state)
        state["boxes"] = [dict(box) for box in state["ai_boxes"]]
        st.rerun()

    if mode == MODE_ADD:
        st.caption("Tap a colony to add a box of typical size, or drag to draw a box.")
    else:
        st.caption("Tap a box to remove it.")
    st.caption("Green = AI detection, magenta = added manually.")

    drawn = Image.fromarray(draw_boxes(state["image"], boxes))
    value = streamlit_image_coordinates(
        drawn,
        key=f"colony_canvas_{state['run_id']}_{mode}",
        use_column_width="always",
        click_and_drag=(mode == MODE_ADD),
    )
    if value is not None:
        signature = tuple(sorted(value.items()))
        if signature != state.get("last_click"):
            state["last_click"] = signature
            handle_click(state, value, mode, cls_name)
            st.rerun()

    if n_total == 0:
        st.info("No colonies. Add boxes manually or lower the confidence threshold and detect again.")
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

    class_names = []
    for cls_id in sorted(model.names):
        class_names.append(model.names[cls_id])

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
            ai_boxes = boxes_from_result(result)
            previous = st.session_state.get("colony_state")
            run_id = 1 if previous is None else previous["run_id"] + 1
            st.session_state["colony_state"] = {
                "run_id": run_id,
                "image": img,
                "ai_boxes": ai_boxes,
                "boxes": [dict(box) for box in ai_boxes],
                "history": [],
                "last_click": None,
            }

    state = st.session_state.get("colony_state")
    if state is not None:
        show_editor(state, class_names, dilution_exp, volume_ml)


colony_app()
