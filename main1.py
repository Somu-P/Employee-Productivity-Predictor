import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import streamlit as st

st.set_page_config(
    page_title="Employee Productivity Prediction",
    page_icon="⌛",
    layout="centered"
)
data = pd.read_csv('productivity_data.csv')
data["stress_levels"] = pd.to_numeric(data["stress_level"], errors='coerce')
data["working_hours"] = pd.to_numeric(data["working_hours"], errors='coerce')
data["leaves_taken"] = pd.to_numeric(data["leaves_taken"], errors='coerce')
data["productivity_rate"] = pd.to_numeric(data["productivity_rate"], errors='coerce')

# Model training
x = data[["stress_level", "working_hours", "leaves_taken"]]
y = data["productivity_rate"]
model = LinearRegression()
model.fit(x, y)

st.image(
    "https://www.activtrak.com/cdn-cgi/image/quality=80,width=1024,format=webp/wp-content/uploads/2024/05/blog-header-how-employee-satisfaction-and-productivity-are-connected-q224.jpg",
    use_column_width=True
)

st.title("📈 Predicting Employee Productivity")
st.subheader("Enter the following details")
# User Inputs
stress_level = st.number_input("Stress Level", min_value=0, max_value=10, step=1)
working_hours = st.number_input("Working Hours", min_value=0, max_value=12)
leaves_taken = st.number_input("No. of Leaves Taken", min_value=0, max_value=30)
predict = st.button("Predict Productivity")

# Prediction and visualization
if predict:
    if stress_level >= 0 and working_hours > 0 and leaves_taken >= 0:
        prediction = model.predict([[stress_level, working_hours, leaves_taken]])
        st.markdown(f"""
            <div class="prediction-box">
                <h2>Predicted Productivity Level:</h2>
                <h1>{prediction[0]:.2f}</h1>
            </div>
            """, unsafe_allow_html=True)
        # Visualization 1: Scatter Plot 
        st.subheader("Working Hours vs Productivity Rate")
        fig, ax = plt.subplots()
        ax.scatter(data["working_hours"], data["productivity_rate"], color="skyblue", label="Actual Data", edgecolor="black")
        ax.set_xlabel("Working Hours", fontsize=12, labelpad=10)
        ax.set_ylabel("Productivity Rate", fontsize=12, labelpad=10)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

        st.write("")

        # Visualization 2: Bar Chart
        avg_productivity = data.groupby("stress_level")["productivity_rate"].mean()
        st.subheader("Average Productivity by Stress Level")
        fig, ax = plt.subplots()
        avg_productivity.plot(kind="bar", color="#a5d6a7", edgecolor="black", ax=ax)
        ax.set_xlabel("Stress Level", fontsize=12, labelpad=10)
        ax.set_ylabel("Average Productivity Rate", fontsize=12, labelpad=10)
        plt.xticks(rotation=0)
        st.pyplot(fig)

    else:
        st.write("Please enter valid inputs")

#Styling 
st.markdown("""
    <style>
    /* Apply a gradient background to the entire page */
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #e0f7fa, #e1bee7);
        color: #1a237e;
    }

    /* Prediction box styling */
    .prediction-box {
        background-color: #ffeb3b;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        color: #1a237e;
        font-weight: bold;
        margin-top: 20px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }

    /* Title and subheader styling */
    .stTitle { color: #1a237e; font-family: 'Poppins', sans-serif; text-align: center; }
    .stSubheader { color: #3949ab; font-family: 'Arial', sans-serif; text-align: center; margin-top: 10px; }

    /* Button styling */
    .stButton button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 8px 20px;
    }

    .stButton button:hover {
        background-color: #388e3c;
    }
    </style>
    """, unsafe_allow_html=True)
