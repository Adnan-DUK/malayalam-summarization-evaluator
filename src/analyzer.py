import re
import unicodedata
import numpy as np
import pandas as pd
from collections import Counter
def safe_divide(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(
            np.asarray(numerator, dtype=float),
            dtype=float
        ),
        where=np.asarray(denominator) != 0
    )
def load_data(file_path):
    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    print("Total records:", len(df))
    return df
def tokenize(text):
    if pd.isna(text):
        return []

    text = str(text).lower()

    text = unicodedata.normalize("NFC", text)

    cleaned_text = ""

    for char in text:
        category = unicodedata.category(char)

        if char.isspace() or category[0] in ("L", "N", "M"):
            cleaned_text += char
        else:
            cleaned_text += " "

    return cleaned_text.split()

def validate_dataframe(df):

    required_columns = [
        "domain",
        "source_text",
        "summary_text"
    ]

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    df = df.copy()

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Dataset contains missing values in required columns."
        )

    return df
def calculate_q4(df):

    df = validate_dataframe(df)

    source_words = np.array([
        len(tokenize(text))
        for text in df["source_text"]
    ])

    summary_words = np.array([
        len(tokenize(text))
        for text in df["summary_text"]
    ])
    compression_ratio = safe_divide(
        summary_words,
        source_words
    )

    novel_percentages = []

    for source, summary in zip(
        df["source_text"],
        df["summary_text"]
    ):

        source_set = set(tokenize(source))
        summary_set = set(tokenize(summary))

        novel_words = summary_set - source_set

        percentage = (
            len(novel_words) / len(summary_set) * 100
            if len(summary_set) > 0 else 0
        )

        novel_percentages.append(percentage)

    novel_percentages = np.array(novel_percentages)

    compression_ratio = np.nan_to_num(
        compression_ratio,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    novel_percentages = np.nan_to_num(
        novel_percentages,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    expected = safe_divide(summary_words, source_words)

    verification = np.allclose(
        compression_ratio,
        expected
    )

    return {
        "source_words": source_words,
        "summary_words": summary_words,
        "compression_ratio": compression_ratio,
        "novel_percentages": novel_percentages,
        "verification": verification
    }


def calculate_q5(df, compression_ratio):

    df = validate_dataframe(df)

    compression_ratio = np.asarray(
        compression_ratio,
        dtype=float
    )

    if len(df) != len(compression_ratio):
        raise ValueError(
            "Compression ratio length must match DataFrame rows."
        )

    very_short = compression_ratio < 0.15
    long_summaries = compression_ratio > 0.60

    retention_values = []

    for source, summary in zip(
        df["source_text"],
        df["summary_text"]
    ):

        source_set = set(tokenize(source))
        summary_set = set(tokenize(summary))

        retention = (
            len(source_set & summary_set)
            / len(source_set) * 100
            if len(source_set) > 0 else 0
        )

        retention_values.append(retention)

    retention_values = np.array(retention_values)

    short_retention = (
        np.mean(retention_values[very_short])
        if np.any(very_short) else 0
    )

    long_retention = (
        np.mean(retention_values[long_summaries])
        if np.any(long_summaries) else 0
    )

    lower_retention = (
        long_retention < short_retention
        if np.any(very_short) and np.any(long_summaries)
        else None
    )

    return {
        "very_short_mask": very_short,
        "long_summaries_mask": long_summaries,
        "retention_values": retention_values,
        "very_short_count": int(np.sum(very_short)),
        "long_summary_count": int(np.sum(long_summaries)),
        "average_short_retention": short_retention,
        "average_long_retention": long_retention,
        "high_compression_has_lower_retention": lower_retention
    }
def calculate_q6(df):

    df = validate_dataframe(df)

    source_len = np.array([
        len(tokenize(text)) for text in df["source_text"]
    ])

    summary_len = np.array([
        len(tokenize(text)) for text in df["summary_text"]
    ])

    X = source_len
    Y = summary_len

    if len(X) < 2:
        return {
            "overall": None,
            "by_domain": {},
            "status": "Insufficient records"
        }

    A = np.column_stack((np.ones(len(X)), X))

    coefficients, _, _, _ = np.linalg.lstsq(
        A, Y, rcond=None
    )

    predicted = A @ coefficients
    errors = Y - predicted

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((Y - np.mean(Y)) ** 2)

    r_squared = (
        1 - ss_res / ss_tot if ss_tot != 0 else 0
    )

    mse = np.mean(errors ** 2)

    overall_results = {
        "intercept": coefficients[0],
        "slope": coefficients[1],
        "r_squared": r_squared,
        "mse": mse,
        "residuals": errors
    }

    domain_results = {}

    for domain in df["domain"].dropna().unique():

        mask = (df["domain"] == domain).to_numpy()

        X_domain = source_len[mask]
        Y_domain = summary_len[mask]

        if len(X_domain) < 2:
            domain_results[domain] = {
                "status": "Insufficient records"
            }
            continue

        A_domain = np.column_stack((
            np.ones(len(X_domain)),
            X_domain
        ))

        coeff, _, _, _ = np.linalg.lstsq(
            A_domain, Y_domain, rcond=None
        )

        predicted_domain = A_domain @ coeff
        errors_domain = Y_domain - predicted_domain

        ss_res_domain = np.sum(errors_domain ** 2)

        ss_tot_domain = np.sum(
            (Y_domain - np.mean(Y_domain)) ** 2
        )

        r2_domain = (
            1 - ss_res_domain / ss_tot_domain
            if ss_tot_domain != 0 else 0
        )

        mse_domain = np.mean(errors_domain ** 2)

        domain_results[domain] = {
            "intercept": coeff[0],
            "slope": coeff[1],
            "r_squared": r2_domain,
            "mse": mse_domain,
            "residuals": errors_domain
        }

    return {
        "overall": overall_results,
        "by_domain": domain_results,
        "status": "Success"
    }
def calculate_q7(df, compression_ratio=None):

    df = validate_dataframe(df).copy()

    if compression_ratio is None:
        source_words = np.array([
            len(tokenize(text))
            for text in df["source_text"]
        ])

        summary_words = np.array([
            len(tokenize(text))
            for text in df["summary_text"]
        ])

        compression_ratio = safe_divide(
            summary_words,
            source_words
        )

    else:
        compression_ratio = np.asarray(
            compression_ratio,
            dtype=float
        )

    if len(df) != len(compression_ratio):
        raise ValueError("Compression ratio length mismatch.")

    df["compression_ratio"] = compression_ratio

    df["source_len"] = df["source_text"].apply(
        lambda x: len(tokenize(x))
    )

    df["summary_len"] = df["summary_text"].apply(
        lambda x: len(tokenize(x))
    )

    result = df.groupby("domain").agg(
        total_records=("summary_text", "count"),
        average_compression_ratio=("compression_ratio", "mean"),
        average_source_length=("source_len", "mean"),
        average_summary_length=("summary_len", "mean"),
        std_summary_length=("summary_len", "std")
    )

    return {
        "domain_analysis": result,
        "overall_statistics": df["summary_len"].describe(),
        "overall_std": df["summary_len"].std()
    }

def calculate_q8(df, compression_ratio):

    df = validate_dataframe(df).copy()

    compression_ratio = np.asarray(
        compression_ratio,
        dtype=float
    )

    if len(df) != len(compression_ratio):
        raise ValueError("Compression ratio length mismatch.")

    compression_ratio = np.nan_to_num(
        compression_ratio,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    df["compression_ratio"] = compression_ratio

    df["source_len"] = df["source_text"].apply(
        lambda x: len(tokenize(x))
    )

    df["length_category"] = pd.cut(
        df["source_len"],
        bins=[-1, 50, 150, float("inf")],
        labels=["Short", "Medium", "Long"],
        include_lowest=True
    )

    pivot = pd.pivot_table(
        df,
        values="compression_ratio",
        index="domain",
        columns="length_category",
        aggfunc="mean",
        margins=True,
        margins_name="Overall",
        observed=False
    )

    return pivot
def calculate_q9(df):

    df = validate_dataframe(df)

    def get_ngrams(tokens, n):
        return [
            tuple(tokens[i:i+n])
            for i in range(len(tokens) - n + 1)
        ]

    precision_values = []
    recall_values = []
    f1_values = []

    for source, summary in zip(
        df["source_text"],
        df["summary_text"]
    ):

        source_tokens = tokenize(source)
        summary_tokens = tokenize(summary)

        # Combine unigram and bigram tokens
        source_ngrams = (
            get_ngrams(source_tokens, 1)
            + get_ngrams(source_tokens, 2)
        )

        summary_ngrams = (
            get_ngrams(summary_tokens, 1)
            + get_ngrams(summary_tokens, 2)
        )

        source_counts = Counter(source_ngrams)
        summary_counts = Counter(summary_ngrams)

        overlap = sum(
            (source_counts & summary_counts).values()
        )

        precision = (
            overlap / sum(summary_counts.values())
            if sum(summary_counts.values()) > 0 else 0
        )

        recall = (
            overlap / sum(source_counts.values())
            if sum(source_counts.values()) > 0 else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    metrics_df = pd.DataFrame({
        "document_id": np.arange(len(df)),
        "domain": df["domain"].values,
        "Precision": precision_values,
        "Recall": recall_values,
        "F1-Score": f1_values
    })

    melted = metrics_df.melt(
        id_vars=["document_id", "domain"],
        value_vars=["Precision", "Recall", "F1-Score"],
        var_name="metric",
        value_name="score"
    )

    f1_results = melted[
        melted["metric"] == "F1-Score"
    ]

    top_indices = (
    f1_results.groupby("domain")["score"]
    .nlargest(5)
    .index.get_level_values(-1)
)

    top_five = (
    f1_results.loc[top_indices]
    .sort_values(
        ["domain", "score"],
        ascending=[True, False]
    )
    .reset_index(drop=True)
)

    return {
        "document_metrics": metrics_df,
        "melted": melted,
        "top_five_per_domain": top_five
    }

def run_analysis(df):

    df = validate_dataframe(df) 
    q4_results = calculate_q4(df)
    ratio = q4_results["compression_ratio"]
    q5_results = calculate_q5(df, ratio)
    q6_results = calculate_q6(df)
    q7_results = calculate_q7(df, ratio)
    q8_results = calculate_q8(df, ratio)
    q9_results = calculate_q9(df)

    return {
        "Q4": q4_results,
        "Q5": q5_results,
        "Q6": q6_results,
        "Q7": q7_results,
        "Q8": q8_results,
        "Q9": q9_results
    }
if __name__ == "__main__":

    file_path = "data/processed/clean_malayalam_summaries.csv"

    df = load_data(file_path)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 2 records:")
    print(df.head(2))

   
    results = run_analysis(df)

    print("\nQ4 RESULTS")
    print("Average compression ratio:",
          np.mean(results["Q4"]["compression_ratio"]))
    print("Average novel word percentage:",
      np.mean(results["Q4"]["novel_percentages"]))

    print("\nQ5 RESULTS")
    print("Very short summaries:", results["Q5"]["very_short_count"])
    print("Long summaries:", results["Q5"]["long_summary_count"])
    print("Average short retention:",
          results["Q5"]["average_short_retention"])
    print("Average long retention:",
          results["Q5"]["average_long_retention"])

    print("\nQ6 RESULTS")
    print("Overall:", {
        key: value
        for key, value in results["Q6"]["overall"].items()
        if key != "residuals"
    })
    print("Domain-wise:")
    for domain, values in results["Q6"]["by_domain"].items():
        print(domain, {
            key: value
            for key, value in values.items()
            if key != "residuals"
        })
    print("\nQ7 RESULTS")

    print("Domain-wise Analysis:")
    print(results["Q7"]["domain_analysis"])

    print("\nOverall Summary Length Statistics:")
    print(results["Q7"]["overall_statistics"])

    print("\nOverall Standard Deviation:")
    print(results["Q7"]["overall_std"])

    print("\nQ8 RESULTS")
    print(results["Q8"])

    print("\nQ9 RESULTS")
    print("Metric counts:")
    print(results["Q9"]["melted"]["metric"].value_counts())

    print("\nTop five records per domain:")
    print(results["Q9"]["top_five_per_domain"])


