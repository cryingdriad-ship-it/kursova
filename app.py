from __future__ import annotations

from io import BytesIO
from typing import Dict, List

import numpy as np
import streamlit as st
from PIL import Image

from segmentation import (
    DEFAULT_MODEL_ID,
    ClothingSegmenter,
    build_binary_mask,
    overlay_mask,
)


st.set_page_config(page_title="Сегментація одягу", layout="wide")
st.title("Сегментація одягу на зображенні")
st.caption("Вебзастосунок виконує ML-сегментацію елементів одягу на фото людини.")


@st.cache_resource(show_spinner=False)
def get_segmenter(model_id: str) -> ClothingSegmenter:
    """Cache model instance so it is loaded once per model_id."""
    return ClothingSegmenter(model_id=model_id)


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def format_class_option(class_id: int, id2label: Dict[int, str]) -> str:
    return f"{class_id}: {id2label.get(class_id, f'class_{class_id}')}"


with st.sidebar:
    st.header("Налаштування")
    model_id = st.text_input("Hugging Face model id", value=DEFAULT_MODEL_ID)
    uploaded_file = st.file_uploader(
        "Завантажте фото людини",
        type=["png", "jpg", "jpeg", "webp"],
        help="Підтримуються файли PNG/JPG/JPEG/WEBP.",
    )
    run_segmentation = st.button("Запустити сегментацію", type="primary", use_container_width=True)


if run_segmentation:
    if uploaded_file is None:
        st.error("Спочатку завантажте зображення.")
    elif not model_id.strip():
        st.error("Вкажіть коректний model id.")
    else:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception as exc:
            st.error("Не вдалося прочитати зображення.")
            st.exception(exc)
        else:
            with st.spinner("Завантаження моделі та сегментація..."):
                try:
                    segmenter = get_segmenter(model_id.strip())
                    output = segmenter.segment(image=image)
                except Exception as exc:
                    st.error("Під час сегментації сталася помилка.")
                    st.exception(exc)
                else:
                    st.session_state["segmentation"] = {
                        "model_id": model_id.strip(),
                        "image_rgb": np.array(image),
                        "id2label": output.id2label,
                        "segmentation_map": output.segmentation_map,
                        "class_presence": output.class_presence,
                        "selected_class_ids": output.selected_class_ids,
                    }
                    st.success("Сегментацію виконано успішно.")


state = st.session_state.get("segmentation")
if state:
    id2label: Dict[int, str] = state["id2label"]
    segmentation_map: np.ndarray = state["segmentation_map"]
    image_rgb: np.ndarray = state["image_rgb"]
    class_presence: Dict[int, Dict[str, object]] = state["class_presence"]

    class_ids: List[int] = sorted(id2label.keys())
    default_selection = [class_id for class_id in state.get("selected_class_ids", []) if class_id in class_ids]
    selected_class_ids = st.multiselect(
        "Оберіть класи для бінарної маски",
        options=class_ids,
        default=default_selection,
        format_func=lambda class_id: format_class_option(class_id, id2label),
    )

    try:
        mask = build_binary_mask(segmentation_map, selected_class_ids)
        overlay = overlay_mask(image_rgb, mask)
    except Exception as exc:
        st.error("Не вдалося побудувати маску або оверлей.")
        st.exception(exc)
    else:
        col_original, col_mask, col_overlay = st.columns(3)

        with col_original:
            st.subheader("Оригінал")
            st.image(image_rgb, use_container_width=True)

        with col_mask:
            st.subheader("Маска")
            st.image(mask, clamp=True, use_container_width=True)

        with col_overlay:
            st.subheader("Накладання маски")
            st.image(overlay, use_container_width=True)

        present_classes = sorted(
            (
                (class_id, info)
                for class_id, info in class_presence.items()
                if int(info.get("pixels", 0)) > 0
            ),
            key=lambda item: int(item[1]["pixels"]),
            reverse=True,
        )

        total_pixels = int(segmentation_map.size)
        st.markdown("### Виявлені класи на зображенні")
        if not present_classes:
            st.info("Класи не виявлені.")
        else:
            for class_id, info in present_classes:
                pixels = int(info["pixels"])
                ratio = (pixels / total_pixels) * 100 if total_pixels else 0.0
                label = str(info["label"])
                st.write(f"- **{label}** (`id={class_id}`): {pixels} px ({ratio:.2f}%)")

        mask_img = Image.fromarray(mask)
        overlay_img = Image.fromarray(overlay)
        st.markdown("### Завантаження результатів")
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="Скачати маску PNG",
                data=image_to_png_bytes(mask_img),
                file_name="mask.png",
                mime="image/png",
                use_container_width=True,
            )
        with dl_col2:
            st.download_button(
                label="Скачати оверлей PNG",
                data=image_to_png_bytes(overlay_img),
                file_name="overlay.png",
                mime="image/png",
                use_container_width=True,
            )
else:
    st.info("Завантажте зображення зліва та натисніть «Запустити сегментацію».")
