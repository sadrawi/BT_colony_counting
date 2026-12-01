import math

import streamlit as st

from common import (
    BASE_DIR,
    count_per_class,
    get_boxes,
    get_model,
    plot_result,
    read_image,
    setup_page,
    show_side_by_side,
)

COLONY_MODEL_PATH = BASE_DIR / "best_colony.pt"

setup_page("i3L Colony Counting", "i3L AI-based Colony Counting")


def sci_latex(value):
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / (10 ** exponent)
    return f"{mantissa:.2f} \\times 10^{{{exponent}}}"


def colony_app():
    model = get_model(COLONY_MODEL_PATH)
    if model is None:
        return
    if model.task == "classify":
        st.error(f"{COLONY_MODEL_PATH.name} is a classification model. This app needs an object detection model.")
        return

    col_a, col_b, col_c = st.columns(3)
    conf = col_a.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, key="colony_conf")
    imgsz = col_b.selectbox("Inference size (px)", (640, 1024, 1280), key="colony_imgsz")
    show_labels = col_c.checkbox("Show labels on boxes", value=False, key="colony_labels")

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
            return

        img = read_image(source_img)
        result = model.predict(img, conf=conf, imgsz=imgsz, max_det=1000)[0]
        show_side_by_side(img, plot_result(result, show_labels=show_labels, line_width=1))

        n_colonies = len(get_boxes(result))
        st.metric("Total colonies", n_colonies)

        counts = count_per_class(result)
        if counts.empty:
            st.info("No colonies detected. Try lowering the confidence threshold.")
            return
        st.dataframe(counts, hide_index=True)

        cfu = n_colonies * (10 ** dilution_exp) / volume_ml
        st.latex(r"\text{CFU/mL} = \frac{N \times 10^{n}}{V}")
        st.latex(
            rf"\text{{CFU/mL}} = \frac{{{n_colonies} \times 10^{{{dilution_exp}}}}}{{{volume_ml:g}}} = {sci_latex(cfu)}"
        )

        if n_colonies < 30 or n_colonies > 300:
            st.warning(
                "Count is outside the 30–300 countable range, so the CFU/mL estimate is less reliable. "
                "Use a plate from a different dilution if available."
            )


colony_app()
