import streamlit as st
import pandas as pd
import plotly.express as px

# Load predictions CSV
df = pd.read_csv("data/current_students_predictions.csv")

st.set_page_config(page_title="Placement Prediction Dashboard", layout="wide")
st.title("📊 Placement Prediction Dashboard")

# Show the dataframe
st.subheader("Predicted Placement Data")
st.dataframe(df)

# Histogram of Placement Probability
fig1 = px.histogram(
    df,
    x="Placement_Probability (%)",
    nbins=10,
    title="Placement Probability Histogram"
)
st.plotly_chart(fig1, use_container_width=True)

# Scatter plot: CGPA vs Placement Probability
fig2 = px.scatter(
    df,
    x="CGPA",
    y="Placement_Probability (%)",
    color="Placement_Probability (%)",
    size="CGPA",
    hover_data=["Suggestions"],
    title="CGPA vs Placement Probability"
)
st.plotly_chart(fig2, use_container_width=True)

# Top students by probability
top_students = df.sort_values(by="Placement_Probability (%)", ascending=False).head(10)
st.subheader("🏆 Top 10 Students by Placement Probability")
st.table(top_students[["Name", "CGPA", "Placement_Probability (%)", "Suggestions"]])

# Filter by minimum placement probability
st.subheader("🔍 Filter Students by Minimum Placement Probability")
min_prob = st.slider("Select minimum probability (%)", 0, 100, 50)
filtered_df = df[df["Placement_Probability (%)"] >= min_prob]
st.write(f"Showing students with probability ≥ {min_prob}%")
st.dataframe(filtered_df)

# Suggestions overview
st.subheader("💡 Suggestions Overview")
st.write("Below are common suggestions given to students:")
suggestions_count = df["Suggestions"].value_counts().reset_index()
suggestions_count.columns = ["Suggestion", "Count"]
fig3 = px.bar(
    suggestions_count,
    x="Suggestion",
    y="Count",
    title="Most Common Suggestions",
    text_auto=True
)
st.plotly_chart(fig3, use_container_width=True)
