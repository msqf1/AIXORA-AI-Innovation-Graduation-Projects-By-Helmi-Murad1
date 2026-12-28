
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="MediScan AI", page_icon="💊")

st.title("💊 MediScan AI")
st.subheader("Intelligence in Every Scan")
st.write("An educational prototype for medicine information search.")

# List and Dictionary: medicine database
medicines = [
    {"name": "Paracetamol", "type": "Pain relief", "info": "Used for pain and fever."},
    {"name": "Ibuprofen", "type": "Anti-inflammatory", "info": "Used for pain and inflammation."},
    {"name": "Amoxicillin", "type": "Antibiotic", "info": "An antibiotic medicine."},
    {"name": "Cetirizine", "type": "Antihistamine", "info": "Used for allergy symptoms."},
    {"name": "Omeprazole", "type": "Stomach medicine", "info": "Reduces stomach acid."},
    {"name": "Aspirin", "type": "Pain relief", "info": "Used for pain and other medical purposes."}
]

# Set: extract unique medicine categories
categories = {medicine["type"] for medicine in medicines}
st.write("Medicine categories:", ", ".join(sorted(categories)))

st.write("### Search for medicine information")
query = st.text_input("Enter a medicine name or related words:")

if query:
    documents = [
        medicine["name"] + " " + medicine["type"] + " " + medicine["info"]
        for medicine in medicines
    ]

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents + [query])
    scores = cosine_similarity(vectors[-1], vectors[:-1]).flatten()

    best_index = scores.argmax()
    best_score = scores[best_index]

    if best_score > 0:
        result = medicines[best_index]
        st.success("Closest matching record")
        st.write("**Name:**", result["name"])
        st.write("**Category:**", result["type"])
        st.write("**Information:**", result["info"])
        st.write("Similarity score:", round(float(best_score), 3))
    else:
        st.warning("No matching information found.")

st.write("### Upload a medicine image")
uploaded_file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Tuple: store fixed image dimensions
    image_size = (image.width, image.height)
    st.write("Image dimensions (width, height):", image_size)

st.info(
    "Educational prototype only. It does not identify medicines from images, "
    "diagnose conditions, or recommend treatments. Never use it to decide what medicine to take."
)

st.caption("Developed by Mohammed Saddam Abdulhameed Al-Qafili and Abdullah Al-Asad")
st.caption("Academic Supervisor: Eng. Helmi Murad")
