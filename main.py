
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def winsorize_series(s):
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return s.clip(lower, upper)

def preprocess_penguins(df):
    df = df.copy()
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]

    target_col = "Species"
    numeric_cols = ["CulmenLength", "CulmenDepth", "FlipperLength", "BodyMass"]
    cat_cols = [c for c in df.columns if c not in numeric_cols + [target_col]]

    # Remove duplicates
    df = df.drop_duplicates().reset_index(drop=True)

    # Handle missing values
    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="most_frequent")
    df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])
    for c in cat_cols:
        df[c] = cat_imputer.fit_transform(df[[c]]).ravel()

    # Outlier capping
    for col in numeric_cols:
        df[col] = winsorize_series(df[col])

    # Encode target
    label_encoder = LabelEncoder()
    df["Species_Label"] = label_encoder.fit_transform(df[target_col])

    # Build preprocessing pipeline
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, cat_cols)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor)
    ])

    # Transform features
    X = df[numeric_cols + cat_cols]
    y = df["Species_Label"]
    X_processed = pipeline.fit_transform(X)

    # Get feature names
    ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    ohe_features = list(ohe.get_feature_names_out(cat_cols))
    processed_cols = numeric_cols + ohe_features

    processed_df = pd.DataFrame(X_processed, columns=processed_cols)
    processed_df["Species_Label"] = y
    processed_df["Species"] = df[target_col]

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        processed_df.drop(["Species_Label", "Species"], axis=1),
        processed_df["Species_Label"],
        test_size=0.2,
        random_state=42,
        stratify=processed_df["Species_Label"]
    )

    train_df = X_train.copy()
    train_df["Species_Label"] = y_train
    train_df["Species"] = label_encoder.inverse_transform(y_train)

    test_df = X_test.copy()
    test_df["Species_Label"] = y_test
    test_df["Species"] = label_encoder.inverse_transform(y_test)

    return processed_df, train_df, test_df


# Streamlit UI
st.title("Penguins Dataset Preprocessing")
st.write("Upload the raw `penguins.csv` dataset, and this app will preprocess it for training.")

uploaded_file = st.file_uploader("Upload penguins.csv", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Raw Data Preview")
    st.dataframe(df.head())

    if st.button("Run Preprocessing"):
        with st.spinner("Preprocessing data..."):
            processed_df, train_df, test_df = preprocess_penguins(df)

        st.success("Preprocessing Completed!")
        st.write("### Processed Data Preview")
        st.dataframe(processed_df.head(10))

        # Show summary
        st.write("### Dataset Shapes")
        st.write(f"- Full processed data: `{processed_df.shape}`")
        st.write(f"- Train set: `{train_df.shape}`")
        st.write(f"- Test set: `{test_df.shape}`")

else:
    st.info("Please upload a `penguins.csv` file to start.")
