import tempfile

import streamlit as st
from PIL import Image

from src.retriever import FashionRetriever
from src.analyzer import FashionAnalyzer


st.set_page_config(
    page_title="FashionLens AI",
    page_icon="👔",
    layout="wide"
)


@st.cache_resource
def load_retriever():
    return FashionRetriever()


@st.cache_resource
def load_analyzer():
    return FashionAnalyzer()


retriever = load_retriever()
analyzer = load_analyzer()


st.title("👔 FashionLens AI")

st.markdown(
    "### AI Powered Fashion Similarity Search"
)


uploaded_file = st.file_uploader(
    "Upload Fashion Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file:

    image = Image.open(uploaded_file)

    st.subheader("📷 Uploaded Image")

    st.image(
        image,
        width=100
    )

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".jpg"
    ) as temp:

        image.save(temp.name)

        analysis = analyzer.analyze(
            temp.name
        )

        results = retriever.search(
            temp.name,
            top_k=5
        )

    # ---------------------------
    # AI ANALYSIS SECTION
    # ---------------------------

    st.subheader("🤖 AI Fashion Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Detected Category",
            analysis["category"]
        )

    with col2:
        st.metric(
            "Confidence",
            f"{analysis['confidence']}%"
        )

    st.divider()

    # ---------------------------
    # SIMILAR PRODUCTS
    # ---------------------------

    st.subheader("🔍 Similar Products")

    for item in results:

        col1, col2 = st.columns([1, 3])

        with col1:

            st.image(
                item["image_path"],
                width=150
            )

        with col2:

            st.subheader(
                item["product"]
            )

            st.write(
                f"🎨 Color: {item['color']}"
            )

            st.write(
                f"👕 Category: {item['category']}"
            )

            st.write(
                f"📏 Distance: {item['distance']:.2f}"
            )

        st.divider()