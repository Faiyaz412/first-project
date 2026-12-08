import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

st.title("Restaurant Tip Predictor")


@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"
    return pd.read_csv(url)


@st.cache_resource
def train_model():
    df = load_data()
    X = df[["total_bill", "size"]]
    y = df["tip"]
    model = LinearRegression()
    model.fit(X, y)
    return model


model = train_model()

st.sidebar.header("Enter the details")
bill = st.sidebar.number_input("Total bill ($)", min_value=1.0, max_value=200.0, value=30.0)
size = st.sidebar.slider("Group size", 1, 8, 2)

if st.button("Predict tip"):
    row = pd.DataFrame([{"total_bill": bill, "size": size}])
    tip = float(model.predict(row)[0])
    st.success(f"Predicted tip: ${tip:.2f} ({tip / bill * 100:.1f}% of the bill)")

st.subheader("About the data")
df = load_data()
st.write(f"{len(df)} real restaurant visits")
st.scatter_chart(df, x="total_bill", y="tip")