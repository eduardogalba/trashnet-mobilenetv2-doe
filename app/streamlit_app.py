from __future__ import annotations

import streamlit as st

from PIL import Image

from app.constants import MODEL_PATH
from app.inference import decode_upload, load_model, predict
from app.recycling_guidance import get_recycling_guidance


# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Madrid Waste Guide",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------
# Image preview configuration
# ---------------------------------------------------------------------

PREVIEW_MAX_WIDTH = 420
PREVIEW_MAX_HEIGHT = 300


def create_image_preview(image: Image.Image) -> Image.Image:
    """
    Create a resized copy for the Streamlit preview.

    The original image is preserved for model inference.
    The aspect ratio is maintained.
    """

    preview = image.copy()

    preview.thumbnail(
        (PREVIEW_MAX_WIDTH, PREVIEW_MAX_HEIGHT),
        Image.Resampling.LANCZOS,
    )

    return preview


# ---------------------------------------------------------------------
# Visual identity
# ---------------------------------------------------------------------

st.markdown(
    """
    <style>
        .stApp {
            background-color: #F7F8F5;
            color: #20262E;
        }

        /*
         * Extra top padding intentionally prevents the hero from sitting
         * underneath Streamlit's top toolbar.
         */
        .block-container {
            max-width: 900px;
            padding-top: 5rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            color: #173F5F;
        }

        /* -------------------------------------------------------------
         * Header
         * ---------------------------------------------------------- */

        .mwg-title {
            color: #173F5F;
            font-size: clamp(2.1rem, 5vw, 3rem);
            font-weight: 750;
            line-height: 1.2;
            margin: 0 0 0.7rem 0;
            padding-top: 0.5rem;
        }

        .mwg-value {
            color: #354553;
            font-size: 1.12rem;
            line-height: 1.55;
            margin-bottom: 0.45rem;
            max-width: 700px;
        }

        .mwg-tech {
            color: #75818A;
            font-size: 0.84rem;
            line-height: 1.4;
            margin-bottom: 2.2rem;
        }

        /* -------------------------------------------------------------
         * Result cards
         * ---------------------------------------------------------- */

        .result-card {
            background: #FFFFFF;
            border: 1px solid #DEE4E8;
            border-radius: 12px;
            padding: 1.25rem;
            margin-bottom: 0.75rem;
            min-height: 180px;
            box-shadow: 0 2px 7px rgba(23, 63, 95, 0.05);
        }

        .card-label {
            color: #6C7881;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            margin-bottom: 0.6rem;
        }

        .card-title {
            color: #173F5F;
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1.25;
        }

        .score {
            color: #2E7D5B;
            font-size: 1.7rem;
            font-weight: 700;
            margin-top: 0.7rem;
        }

        .score-label {
            color: #75818A;
            font-size: 0.90rem;
        }

        .container-pill {
            display: inline-block;
            color: white;
            padding: 0.45rem 0.8rem;
            margin-top: 0.8rem;
            border-radius: 999px;
            font-weight: 700;
        }

        /* -------------------------------------------------------------
         * Guidance
         * ---------------------------------------------------------- */

        .warning-box {
            background: #FFF8E6;
            border-left: 4px solid #D6A72C;
            color: #4C4434;
            padding: 0.9rem 1rem;
            border-radius: 5px;
            margin: 1rem 0;
            line-height: 1.5;
        }

        /* -------------------------------------------------------------
         * Footer
         * ---------------------------------------------------------- */

        .footer {
            margin-top: 4rem;
            padding-top: 1.5rem;
            padding-bottom: 1rem;
            border-top: 1px solid #D8DFE3;
            color: #707B83;
            font-size: 0.82rem;
            line-height: 1.6;
        }

        .footer-brand {
            color: #173F5F;
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }

        .footer-description {
            color: #46545F;
            margin-bottom: 0.8rem;
        }

        .footer-meta {
            color: #65727C;
            margin-bottom: 1rem;
        }

        .footer-disclaimer {
            color: #7B858C;
            font-size: 0.78rem;
            max-width: 720px;
        }

        /* -------------------------------------------------------------
         * Buttons
         * ---------------------------------------------------------- */

        div.stButton > button[kind="primary"] {
            background-color: #173F5F;
            border-color: #173F5F;
            border-radius: 8px;
            font-weight: 700;
            min-height: 3rem;
        }

        div.stButton > button[kind="primary"]:hover {
            background-color: #2E7D5B;
            border-color: #2E7D5B;
        }

        /* -------------------------------------------------------------
         * Responsive adjustments
         * ---------------------------------------------------------- */

        @media (max-width: 700px) {
            .block-container {
                padding-top: 4.5rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }

            .mwg-title {
                font-size: 2.15rem;
            }

            .mwg-value {
                font-size: 1rem;
            }

            .result-card {
                min-height: unset;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------

@st.cache_resource(
    show_spinner="Loading waste classifier..."
)
def get_model():
    return load_model(MODEL_PATH)


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------

st.markdown(
    """
    <div class="mwg-title">
        ♻️ Madrid Waste Guide
    </div>

    <div class="mwg-value">
        <strong>Take a photo. Identify the waste.</strong><br>
        Find the right way to recycle it in Madrid.
    </div>

    <div class="mwg-tech">
        MobileNetV2 waste classification ·
        Recycling guidance for Madrid
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------

st.subheader("📷 Upload your waste item")

st.caption(
    "Use a clear photo containing one main object · "
    "JPG, JPEG or PNG · Maximum 10 MB"
)

uploaded = st.file_uploader(
    "Choose waste image",
    type=[
        "jpg",
        "jpeg",
        "png",
    ],
    label_visibility="collapsed",
)


# ---------------------------------------------------------------------
# Image and inference
# ---------------------------------------------------------------------

if uploaded is not None:
    try:
        image = decode_upload(
            uploaded.getvalue()
        )

        # -------------------------------------------------------------
        # Standardized image preview
        # -------------------------------------------------------------

        preview_image = create_image_preview(
            image
        )

        st.image(
            preview_image,
            caption="Uploaded image",
            use_container_width=False,
        )

        identify = st.button(
            "Identify waste",
            type="primary",
            use_container_width=True,
        )

        if identify:
            with st.spinner(
                    "Identifying waste..."
            ):
                result = predict(
                    get_model(),
                    image,
                )

            guidance = (
                get_recycling_guidance(
                    result.label
                )
            )

            st.divider()

            # ---------------------------------------------------------
            # Main result
            # ---------------------------------------------------------

            left, right = st.columns(
                2,
                gap="medium",
            )

            # Classification
            with left:
                st.html(
                    f"""
                    <div class="result-card">

                        <div class="card-label">
                            Classification
                        </div>

                        <div class="card-title">
                            {guidance.icon}
                            {guidance.display_name}
                        </div>

                        <div class="score">
                            {result.score:.1%}
                        </div>

                        <div class="score-label">
                            model score
                        </div>

                    </div>
                    """
                )

            # Recycling guidance
            with right:
                st.html(
                    f"""
                    <div class="result-card">

                        <div class="card-label">
                            Recycling guidance · Madrid
                        </div>

                        <div class="card-title">
                            {guidance.fraction}
                        </div>

                        <div
                            class="container-pill"
                            style="
                                background-color:
                                {guidance.container_hex};
                            "
                        >
                            {guidance.container_name}
                        </div>

                    </div>
                    """
                )

            # ---------------------------------------------------------
            # Guidance instructions
            # ---------------------------------------------------------

            st.subheader(
                "Before disposing"
            )

            for instruction in (
                    guidance.instructions
            ):
                st.markdown(
                    f"✓ {instruction}"
                )

            if guidance.warning:
                st.markdown(
                    f"""
                    <div class="warning-box">
                        <strong>
                            ⚠️ Check the item
                        </strong>
                        <br>
                        {guidance.warning}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # ---------------------------------------------------------
            # Detailed model scores
            # ---------------------------------------------------------

            with st.expander(
                    "View all model scores"
            ):
                st.caption(
                    "Softmax scores describe the model output. "
                    "They are not calibrated probabilities "
                    "of correctness."
                )

                sorted_scores = sorted(
                    result.probabilities.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )

                for (
                        label,
                        score,
                ) in sorted_scores:

                    display_label = (
                        "Other waste"
                        if label == "trash"
                        else label.capitalize()
                    )

                    label_column, score_column = (
                        st.columns(
                            [4, 1]
                        )
                    )

                    with label_column:
                        st.write(
                            f"**{display_label}**"
                        )

                    with score_column:
                        st.write(
                            f"{score:.1%}"
                        )

            # ---------------------------------------------------------
            # Scope / guidance disclaimer
            # ---------------------------------------------------------

            st.info(
                "The classifier identifies the visual category "
                "of an item. The correct disposal route can also "
                "depend on its actual material, composition and "
                "condition."
            )

            st.markdown(
                """
                **Need more detail?**

                [Check the official waste-disposal information
                provided by Ayuntamiento de Madrid](https://www.madrid360.es/medio-ambiente/limpieza-y-residuos/)
                """
            )

    except (
            ValueError,
            FileNotFoundError,
            OSError,
    ) as exc:
        st.error(
            str(exc)
        )

    except Exception:
        st.error(
            "The image could not be classified. "
            "Check the application logs for details."
        )


# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------

st.html(
    """
    <div class="footer">

        <div class="footer-brand">
            ♻️ Madrid Waste Guide
        </div>

        <div class="footer-description">
            Waste classification and recycling guidance for Madrid
        </div>

        <div class="footer-meta">
            Software Verification &amp; Validation ·
            Universidad Politécnica de Madrid
        </div>

        <div class="footer-disclaimer">
            Recycling guidance is based on publicly available
            information from Ayuntamiento de Madrid.
            Madrid Waste Guide is an independent university project
            and is not affiliated with or endorsed by
            Ayuntamiento de Madrid.
        </div>

    </div>
    """
)
