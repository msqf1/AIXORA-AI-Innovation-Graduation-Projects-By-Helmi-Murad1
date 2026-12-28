
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="MediScan AI", page_icon="💊", layout="wide")

medicines = [
    {"name": "Paracetamol", "type": "Pain and Fever", "info": "Used for pain and fever relief."},
    {"name": "Ibuprofen", "type": "Anti-inflammatory", "info": "Used for pain and inflammation."},
    {"name": "Amoxicillin", "type": "Antibiotic", "info": "Antibiotic. Use only when prescribed."},
    {"name": "Cetirizine", "type": "Antihistamine", "info": "Used for allergy symptoms."},
    {"name": "Omeprazole", "type": "Acid reduction", "info": "Used for acid-related conditions."},
    {"name": "Aspirin", "type": "Pain relief", "info": "Has important bleeding precautions."}
]

st.markdown("""
# 💊 MediScan AI
### Intelligence in Every Scan
An AI-powered educational medicine information prototype.
""")

st.info("Academic prototype only. Not a medical diagnosis or a medicine identification service.")

st.subheader("📷 Upload Medicine Image")

uploaded = st.file_uploader(
    "Upload a medicine package image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded Medicine Image", width=350)
    st.success("Image uploaded successfully.")

st.divider()

st.subheader("🔍 Smart Medicine Search")

query = st.text_input("Enter medicine name or active ingredient")

if st.button("Analyze Medicine", type="primary"):
    if query.strip():
        documents = [
            m["name"] + " " + m["type"] + " " + m["info"]
            for m in medicines
        ]

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform(documents + [query])

        scores = cosine_similarity(
            vectors[-1], vectors[:-1]
        ).flatten()

        best = scores.argsort()[::-1][:3]

        st.subheader("Search Results")

        for index in best:
            medicine = medicines[index]
            score = scores[index]

            with st.container(border=True):
                st.markdown("### " + medicine["name"])
                st.write("Category:", medicine["type"])
                st.write("Information:", medicine["info"])
                st.progress(float(score))
                st.caption(f"Text similarity: {score:.1%}")

    else:
        st.warning("Please enter a medicine name.")

st.divider()

st.subheader("About the Project")

st.write("""
MediScan AI is an educational project demonstrating
Python, artificial intelligence concepts, text processing,
and medicine information retrieval.
""")

st.warning("""
Never use this prototype to identify an unknown medicine,
choose a treatment, or determine a dose.
Always consult a pharmacist or qualified healthcare professional.
""")

st.caption(
    "Developed by Mohammed Saddam Al-Qafili and Abdullah Al-Asad"
)

st.caption("Under the supervision of Eng. Helmi Murad")
