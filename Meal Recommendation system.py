import streamlit as st
import joblib
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Kerala Meal Recommender",
    page_icon="🍽️",
    layout="centered"
)

# ---------------- LOAD SAVED FILES ----------------
@st.cache_resource
def load_assets():
    cv = joblib.load(r"C:\Users\user\count_vectorizer.pkl")
    knn = joblib.load(r"C:\Users\user\knn_recommender.pkl")
    df = pd.read_pickle(r"C:\Users\user\recipes_data.pkl")
    return cv, knn, df

cv, knn, df = load_assets()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🍛 About This App")
st.sidebar.write(
    """
    **Ingredient-Based Meal Recommendation System**

    - Machine Learning: KNN  
    - Feature Extraction: CountVectorizer  
    - Input: Ingredients  
    - Output: Top 5 Recipes + Cooking Method  
    """
)

# ---------------- TITLE ----------------
st.title("🌴 Kerala Meal Recommendation System")
st.caption("Enter the ingredients you have and get recipe suggestions")

st.divider()

# ---------------- USER INPUT ----------------
user_ingredients = st.text_input(
    "🧂 Enter available ingredients",
    placeholder="rice coconut oil salt"
)

# ---------------- PREDICTION ----------------
if st.button("🔍 Recommend Recipes"):

    if user_ingredients.strip() == "":
        st.warning("Please enter at least one ingredient.")

    else:
        user_vector = cv.transform([user_ingredients])

        # ✅ ZERO-VECTOR CHECK (IMPORTANT)
        if user_vector.nnz == 0:
            st.error(
                "❌ No matching ingredients found in our recipe database.\n\n"
                "Please try entering common ingredients like rice, coconut, onion, chilli, etc."
            )

        else:
            distances, indices = knn.kneighbors(user_vector)

            st.success("✅ Top 5 Recommended Recipes")

            for i, idx in enumerate(indices[0], start=1):
                recipe = df.iloc[idx]

                st.subheader(f"🍽 {i}. {recipe['recipe_name']}")
                st.markdown(f"**🧂 Ingredients:** {recipe['ingredients_cleaned']}")
                st.markdown("**👨‍🍳 Cooking Method:**")
                st.write(recipe["method"])
                st.divider()

