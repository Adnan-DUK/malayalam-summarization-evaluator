
import argparse
from pathlib import Path
import pandas as pd

from src.ingestion import (
    read_dataset,
    process_dataset,
    export_clean_data,
    write_audit_log,
    MalayalamSummaryEvaluator
)

from src.analyzer import run_analysis

from src.visualizer import (
    prepare_visualization_data,
    plot_primary_envelope,
    plot_domain_compression,
    plot_domain_kde,
    plot_correlation_heatmap,
    prepare_dashboard_data,
    create_interactive_dashboard
)


def run_ingestion(project_root):

    datasets = [
        ("malayalam_bible.csv", "Bible"),
        ("malayalam_news.csv", "News"),
        ("malayalam_quran.csv", "Quran"),
        ("malayalam_tweets.csv", "Tweets")
    ]

    all_records = []

    print("\nSTAGE 1: DATA INGESTION")
    print("=" * 45)

    for filename, domain in datasets:

        file_path = project_root / "data" / "raw" / filename

        print(f"\nLoading {domain} dataset...")

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {file_path}"
            )

        records = read_dataset(file_path, domain)

        all_records.extend(records)

        print(f"Records loaded: {len(records)}")

    print("\nValidating records...")

    valid_records, invalid_records = process_dataset(all_records)

    output_folder = project_root / "data" / "processed"
    output_folder.mkdir(parents=True, exist_ok=True)

    clean_file = output_folder / "clean_malayalam_summaries.csv"
    audit_file = output_folder / "summarization_audit.log"

    export_clean_data(valid_records, clean_file)

    write_audit_log(
        len(all_records),
        valid_records,
        invalid_records,
        audit_file
    )

    print("\nINGESTION SUMMARY")
    print("-" * 35)
    print("Total records:", len(all_records))
    print("Valid records:", len(valid_records))
    print("Rejected records:", len(invalid_records))

    return clean_file


def run_q3(clean_file, output_folder, extractive_limit):

    print("\nSTAGE 2: EXTRACTIVE EVALUATION (Q3)")
    print("=" * 45)

    evaluator = MalayalamSummaryEvaluator()

    evaluator.load_from_csv(clean_file)

    if extractive_limit > 0:
        evaluator.df = evaluator.df.head(extractive_limit).copy()
        print("Records selected for Q3:", len(evaluator.df))
    else:
        print("Processing the complete dataset for Q3.")

    results = evaluator.score_extractive_sentences(top_k=2)

    report_df, domain_report = evaluator.summary_report()

    report_df.to_csv(
        output_folder / "q3_evaluation_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    domain_report.to_csv(
        output_folder / "q3_domain_report.csv",
        encoding="utf-8-sig"
    )

    print("Q3 evaluation completed.")

    return results


def run_analyzer(clean_file, output_folder):

    print("\nSTAGE 3: NUMPY AND PANDAS ANALYSIS (Q4-Q9)")
    print("=" * 45)

    df = pd.read_csv(clean_file)

    results = run_analysis(df)

    # Q4: Document-level compression and novel word percentages
    q4_df = df[["domain"]].copy()

    q4_df["compression_ratio"] = results["Q4"]["compression_ratio"]
    q4_df["novel_percentage"] = results["Q4"]["novel_percentages"]

    q4_df.to_csv(
        output_folder / "q4_document_metrics.csv",
        index=False
    )

    # Q5: Compression outlier and lexical retention metrics
    q5_df = pd.DataFrame({
        "domain": df["domain"],
        "compression_ratio": results["Q4"]["compression_ratio"],
        "retention_percentage": results["Q5"]["retention_values"],
        "very_short": results["Q5"]["very_short_mask"],
        "long_summary": results["Q5"]["long_summaries_mask"]
    })

    q5_df.to_csv(
        output_folder / "q5_outlier_analysis.csv",
        index=False
    )

    # Q6: Regression results
    q6_overall = {
        key: value
        for key, value in results["Q6"]["overall"].items()
        if key != "residuals"
    }

    q6_domain = []

    for domain, values in results["Q6"]["by_domain"].items():

        row = {"domain": domain}

        row.update({
            key: value
            for key, value in values.items()
            if key != "residuals"
        })

        q6_domain.append(row)

    pd.DataFrame([q6_overall]).to_csv(
        output_folder / "q6_overall_regression.csv",
        index=False
    )

    pd.DataFrame(q6_domain).to_csv(
        output_folder / "q6_domain_regression.csv",
        index=False
    )

    # Q7: Domain-wise statistics
    results["Q7"]["domain_analysis"].to_csv(
        output_folder / "q7_domain_statistics.csv"
    )

    results["Q7"]["overall_statistics"].to_csv(
        output_folder / "q7_overall_statistics.csv"
    )

    # Q8: Length category pivot table
    results["Q8"].to_csv(
        output_folder / "q8_length_category_pivot.csv"
    )

    # Q9: Precision, Recall and F1 metrics
    results["Q9"]["document_metrics"].to_csv(
        output_folder / "q9_document_metrics.csv",
        index=False
    )

    results["Q9"]["melted"].to_csv(
        output_folder / "q9_melted_metrics.csv",
        index=False
    )

    results["Q9"]["top_five_per_domain"].to_csv(
        output_folder / "q9_top_five_per_domain.csv",
        index=False
    )

    print("\nANALYSIS COMPLETED")
    print("Q4: Compression and novel word analysis")
    print("Q5: Compression outlier analysis")
    print("Q6: Regression analysis")
    print("Q7: Domain statistics")
    print("Q8: Length category pivot table")
    print("Q9: Precision, Recall and F1 analysis")

    return results

def run_visualizer(clean_file, analysis_results, project_root):

    print("\nSTAGE 4: DATA VISUALIZATION (Q10-Q12)")
    print("=" * 45)

    # Load clean dataset
    df = pd.read_csv(clean_file)

    # Prepare visualization data
    df = prepare_visualization_data(df)

    # Create output directory
    figure_folder = project_root / "reports" / "figures"
    figure_folder.mkdir(parents=True, exist_ok=True)

    # Q10: Primary envelope scatter plot
    plot_primary_envelope(
        df["source_words"],
        df["summary_words"],
        figure_folder
    )

    # Q11: Domain compression violin plot
    plot_domain_compression(df, figure_folder)

    # Q11: Domain KDE plot
    plot_domain_kde(df, figure_folder)

    # Q11: Correlation heatmap
    plot_correlation_heatmap(df, figure_folder)

    # Q12: Prepare interactive dashboard data
    dashboard_df = prepare_dashboard_data(
        df,
        analysis_results["Q4"],
        analysis_results["Q9"]["document_metrics"]
    )

    # Q12: Generate interactive dashboard
    dashboard_path = project_root / "reports" / "interactive_dashboard.html"

    create_interactive_dashboard(
        dashboard_df,
        dashboard_path
    )

    print("\nVISUALIZATION COMPLETED")
    print("Q10: Primary envelope plot")
    print("Q11: Domain distribution, KDE and correlation")
    print("Q12: Interactive dashboard")

def main():

    parser = argparse.ArgumentParser(
        description="Malayalam Multi-Domain Summarization Pipeline"
    )

    parser.add_argument(
        "--extractive-limit",
        type=int,
        default=100,
        help="Number of records for Q3. Use 0 for the complete dataset."
    )

    args = parser.parse_args()

    if args.extractive_limit < 0:
        parser.error("--extractive-limit cannot be negative")

    project_root = Path(__file__).resolve().parent

    output_folder = project_root / "data" / "processed"
    output_folder.mkdir(parents=True, exist_ok=True)

    print("\nMALAYALAM SUMMARIZATION PIPELINE")
    print("=" * 45)

    try:
        # Stage 1: Data ingestion (Q1-Q2)
        clean_file = run_ingestion(project_root)

        # Stage 2: Extractive evaluation (Q3)
        run_q3(
            clean_file,
            output_folder,
            args.extractive_limit
        )

        # Stage 3: NumPy and Pandas analysis (Q4-Q9)
        analysis_results = run_analyzer(
            clean_file,
            output_folder
        )

        # Stage 4: Data visualization (Q10-Q12)
        run_visualizer(
            clean_file,
            analysis_results,
            project_root
        )

        print("\n" + "=" * 45)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 45)

    except Exception as error:
        print("\nPIPELINE FAILED!")
        print("Error:", error)

        raise SystemExit(1)


if __name__ == "__main__":
    main()