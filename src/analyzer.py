
import numpy as np
import pandas as pd


def load_data(file_path):
    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    print("Total records:", len(df))

    return df


def calculate_q4(df):
    source_words = np.array([len(text.split()) for text in df["source_text"]])

    summary_words = np.array([len(text.split()) for text in df["summary_text"]])

    compression_ratio = np.divide(summary_words, source_words)

    novel_percentages = []

    for source, summary in zip(df["source_text"], df["summary_text"]):
        source_set = set(source.lower().split())
        summary_set = set(summary.lower().split())

        novel_words = summary_set - source_set

        percentage = (len(novel_words) / len(summary_set)) * 100

        novel_percentages.append(percentage)

    novel_percentages = np.array(novel_percentages)

    expected = np.array([
        summary / source
        for source, summary in zip(source_words, summary_words)
    ])

    print("Compression verification:", np.allclose(compression_ratio, expected))

    return source_words, summary_words, compression_ratio, novel_percentages


def calculate_q5(df, compression_ratio):
    very_short = compression_ratio < 0.15
    long_summaries = compression_ratio > 0.60

    print("\nQ5 RESULTS")

    print("Very short summaries:", np.sum(very_short))
    print("Long summaries:", np.sum(long_summaries))

    print("Mean compression ratio:", np.mean(compression_ratio))
    print("Standard deviation:", np.std(compression_ratio))

    df["compression_ratio"] = compression_ratio

    short_data = df[very_short]
    long_data = df[long_summaries]

    print("Very short summary count:", len(short_data))
    print("Long summary count:", len(long_data))
        
    retention_values = []

    for source, summary in zip(df["source_text"], df["summary_text"]):
        source_set = set(source.lower().split())
        summary_set = set(summary.lower().split())

        retention = (len(source_set & summary_set) / len(source_set)) * 100

        retention_values.append(retention)

    retention_values = np.array(retention_values)

    print("Average lexical retention:", np.mean(retention_values))

    return very_short, long_summaries
def calculate_q6(df):

    print("\nQ6 RESULTS")

    df["source_len"] = df["source_text"].apply(lambda x: len(x.split()))
    df["summary_len"] = df["summary_text"].apply(lambda x: len(x.split()))

    for domain in df["domain"].unique():

        domain_data = df[df["domain"] == domain]

        X = domain_data["source_len"].to_numpy()
        Y = domain_data["summary_len"].to_numpy()

        A = np.column_stack((np.ones(len(X)), X))

        coefficients, residuals, rank, singular_values = np.linalg.lstsq(A, Y, rcond=None)

        b0 = coefficients[0]
        b1 = coefficients[1]

        predicted = A @ coefficients

        errors = Y - predicted

        mse = np.mean(errors ** 2)

        print("\nDomain:", domain)
        print("Intercept (b0):", b0)
        print("Slope (b1):", b1)
        print("Mean Squared Error:", mse)
def calculate_q7(df):

    print("\nQ7 RESULTS")

    df["summary_len"] = df["summary_text"].apply(lambda x: len(x.split()))

    result = df.groupby("domain").agg(
        total_records=("summary_text", "count"),
        average_compression_ratio=("compression_ratio", "mean")
    )

    print("\nDomain-wise Analysis:")
    print(result)

    print("\nSummary Length Statistics:")
    print(df["summary_len"].describe())

    print("\nStandard Deviation of Summary Length:")
    print(df["summary_len"].std())
def calculate_q8(df):

    print("\nQ8 RESULTS")

    df["source_len"] = df["source_text"].apply(lambda x: len(x.split()))

    df["length_category"] = pd.cut(
        df["source_len"],
        bins=[0, 50, 150, float("inf")],
        labels=["Short", "Medium", "Long"]
    )

    pivot = pd.pivot_table(
        df,
        values="compression_ratio",
        index="domain",
        columns="length_category",
        aggfunc="mean",
        margins=True,
        observed=False
    )

    print("\nAverage Compression Ratio by Domain and Length:")
    print(pivot)

if __name__ == "__main__":
    file_path = "data/processed/clean_malayalam_summaries.csv"

    df = load_data(file_path)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 2 records:")
    print(df.head(2))

    source, summary, ratio, novel = calculate_q4(df)

    print("\nQ4 RESULTS")
    print("Average compression ratio:", np.mean(ratio))
    print("Average novel word percentage:", np.mean(novel))
    print("First 5 compression ratios:", ratio[:5])

    very_short, long_summaries = calculate_q5(df, ratio)
    calculate_q6(df)
    calculate_q7(df)
    calculate_q8(df)

