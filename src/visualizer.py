import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns
import pandas as pd
import plotly.express as px


def plot_primary_envelope(source_words, summary_words, output_dir="reports/figures"):
    """
    Plot source length against summary length,
    including an OLS trendline and compression envelope.
    """

    # Create the output directory if it does not exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Convert input data into NumPy arrays
    source_words = np.asarray(source_words)
    summary_words = np.asarray(summary_words)
       
        # Create the figure and axes
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot source length against summary length
    ax.scatter(
        source_words,
        summary_words,
        alpha=0.35,
        s=12,
        label="Documents"
    )

        # Calculate the OLS regression line
    slope, intercept = np.polyfit(source_words, summary_words, 1)

    # Generate predicted values
    regression_line = slope * source_words + intercept

    # Sort values so the line is drawn correctly
    sorted_indices = np.argsort(source_words)

    ax.plot(
        source_words[sorted_indices],
        regression_line[sorted_indices],
        color="red",
        linewidth=2,
        label="OLS Regression Line"
    )

        # Generate compression envelope boundaries
    x_values = np.linspace(
        0,
        np.max(source_words),
        100
    )

    lower_envelope = 0.15 * x_values
    upper_envelope = 0.60 * x_values

    # Plot envelope boundaries
    ax.plot(
        x_values,
        lower_envelope,
        color="green",
        linestyle="--",
        label="15% Compression"
    )

    ax.plot(
        x_values,
        upper_envelope,
        color="orange",
        linestyle="--",
        label="60% Compression"
    )

    # Add axis labels and title
    ax.set_xlabel("Source Text Length (Words)")
    ax.set_ylabel("Summary Text Length (Words)")
    ax.set_title("Source Length vs Summary Length")

    # Add grid
    ax.grid(alpha=0.3)

    # Display the legend
    ax.legend()

    plt.show()

    print("Data prepared for primary envelope plot.")
    print("Number of documents:", len(source_words))

        # Improve plot appearance
    ax.set_xlabel("Source Text Length (Words)")
    ax.set_ylabel("Summary Text Length (Words)")
    ax.set_title("Malayalam Summarization: Source vs Summary Length")

    ax.grid(alpha=0.3)

    # Display all plot elements in the legend
    ax.legend(loc="upper left", frameon=True)

    # Adjust spacing
    fig.tight_layout()

    # Save the figure
    save_path = output_path / "primary_envelope.png"

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("Primary envelope plot saved to:", save_path)

    plt.close(fig)


def prepare_visualization_data(df):
    """
    Prepare document-level data for Q11 visualizations.
    """

    df = df.copy()

    # Calculate word counts
    df["source_words"] = df["source_text"].astype(str).str.split().str.len()
    df["summary_words"] = df["summary_text"].astype(str).str.split().str.len()

    # Calculate compression ratio
    df["compression_ratio"] = (
        df["summary_words"] / df["source_words"]
    )

    return df

def plot_domain_compression(df, output_dir="reports/figures"):

    # Prepare output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))

    # Draw violin plot
    sns.violinplot(
        data=df,
        x="domain",
        y="compression_ratio",
        ax=ax,
        inner="quartile"
    )

    # Add labels and title
    ax.set_title("Compression Ratio Distribution Across Domains")
    ax.set_xlabel("Domain")
    ax.set_ylabel("Compression Ratio")

    # Add grid
    ax.grid(axis="y", alpha=0.3)

    # Remove unnecessary borders
    sns.despine()

    plt.tight_layout()

    # Save figure
    save_path = output_path / "distribution_regimes.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    print("Violin plot saved to:", save_path)

    plt.close(fig)

def plot_domain_kde(df, output_dir="reports/figures"):

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot KDE curve for each domain
    for domain in df["domain"].unique():

        domain_data = df.loc[
            df["domain"] == domain,
            "compression_ratio"
        ]

        sns.kdeplot(
            data=domain_data,
            ax=ax,
            label=domain,
            fill=False
        )

    ax.set_title("Compression Ratio Density Across Domains")
    ax.set_xlabel("Compression Ratio")
    ax.set_ylabel("Density")

    ax.legend(title="Domain")
    ax.grid(alpha=0.3)

    sns.despine()
    fig.tight_layout()

    save_path = output_path / "domain_kde.png"

    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    print("KDE plot saved to:", save_path)

    plt.close(fig)

def plot_correlation_heatmap(df, output_dir="reports/figures"):

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Select numerical features
    features = df[
        ["source_words", "summary_words", "compression_ratio"]
    ]

    # Calculate Pearson correlation
    correlation = features.corr(method="pearson")

    # Create heatmap
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Feature Correlation Heatmap")

    fig.tight_layout()

    save_path = output_path / "correlation_heatmap.png"

    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    print("Correlation heatmap saved to:", save_path)

    plt.close(fig)

def prepare_dashboard_data(df, q4_results, q9_results):

    dashboard_df = df.copy()

    # Add compression ratio from Q4
    dashboard_df["compression_ratio"] = q4_results["compression_ratio"]

    # Add F1 score from Q9
    dashboard_df["F1-Score"] = q9_results["F1-Score"].values
    dashboard_df["document_id"] = q9_results["document_id"].values

    return dashboard_df

def create_interactive_dashboard(
    df,
    output_path="reports/interactive_dashboard.html"
):
    # Create output directory
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Create interactive scatter plot
    fig = px.scatter(
        df,
        x="compression_ratio",
        y="F1-Score",
        color="domain",
        hover_data=[
            "document_id",
            "source_text",
            "summary_text"
        ],
        title="Malayalam Text Summarization Evaluation",
        labels={
            "compression_ratio": "Compression Ratio",
            "F1-Score": "F1 Score",
            "domain": "Domain"
        }
    )

    # Get available domains
    domains = sorted(df["domain"].dropna().unique())

    # Create dropdown buttons
    buttons = [
        dict(
            label="All Domains",
            method="update",
            args=[
                {"visible": [True] * len(fig.data)}
            ]
        )
    ]

    # Add individual domain filters
    for domain in domains:

        visibility = [
            trace.name == domain
            for trace in fig.data
        ]

        buttons.append(
            dict(
                label=domain,
                method="update",
                args=[
                    {"visible": visibility}
                ]
            )
        )

    # Configure dashboard layout
    fig.update_layout(
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                showactive=True,
                x=1.02,
                y=1
            )
        ],
        xaxis_title="Compression Ratio",
        yaxis_title="F1 Score",
        template="plotly_white",
        height=650
    )

    # Generate HTML dashboard
    fig.write_html(
        str(output_file),
        include_plotlyjs=True
    )

    print("Interactive dashboard saved to:", output_file)
    print("Visualization Completed !")
