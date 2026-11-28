import pandas as pd
import csv
from pathlib import Path
from datetime import datetime
import re


def read_dataset(file_path, domain):

    records = []
    file_path = Path(file_path)

    try:
        with open(file_path, "r", encoding="utf-8-sig", newline="") as file:

            reader = csv.DictReader(file)

            try:
                for row_number, row in enumerate(reader, start=2):

                    record = {
                        "domain": domain,
                        "source_text": row.get("Text"),
                        "summary_text": row.get("Summary"),
                        "source_file": file_path.name,
                        "row_number": row_number
                    }

                    # Extra values mean the CSV row has too many columns
                    if None in row:
                        record["_read_error"] = (
                            "Unexpected extra columns in CSV row"
                        )

                    records.append(record)

            except (csv.Error, ValueError, IndexError) as error:

                # Preserve the faulty row information for the audit
                records.append({
                    "domain": domain,
                    "source_text": "",
                    "summary_text": "",
                    "source_file": file_path.name,
                    "row_number": reader.line_num,
                    "_read_error": f"CSV reading error: {error}"
                })

    except OSError as error:
        raise OSError(f"Could not open {file_path}: {error}")

    return records



def validate_record(record):

    if "_read_error" in record:
        return False, record["_read_error"]

    valid_domains = ["Bible", "News", "Quran", "Tweets"]


    required_fields = ["domain", "source_text", "summary_text"]

    for field in required_fields:
        if field not in record:
            return False, f"Missing field: {field}"

    domain = record["domain"]
    source = record["source_text"]
    summary = record["summary_text"]

   
    if not isinstance(source, str) or not source.strip():
        return False, "Empty or invalid source text"

    if not isinstance(summary, str) or not summary.strip():
        return False, "Empty or invalid summary text"


    if domain not in valid_domains:
        return False, f"Invalid domain: {domain}"

    if source.strip() == summary.strip():
        return False, "Source and summary are identical"

    source_words = len(source.split())
    summary_words = len(summary.split())
  
    if summary_words >= source_words:
        return False, "Summary is not shorter than source"

    return True, "Valid record"

def process_dataset(records):

    valid_records = []
    invalid_records = []

    for record in records:

        is_valid, reason = validate_record(record)

        if is_valid:
            valid_records.append(record)

        else:
            # Keep the rejected record along with the reason
            rejected = record.copy()
            rejected["reason"] = reason

            invalid_records.append(rejected)

    return valid_records, invalid_records


def export_clean_data(valid_records, output_path):

    output_path = Path(output_path)

    # Create the folder if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    columns = ["domain", "source_text", "summary_text"]

    with open(output_path, "w", encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=columns)

        # Add column names
        writer.writeheader()

        # Save each valid record
        for record in valid_records:
            writer.writerow({
                "domain": record["domain"],
                "source_text": record["source_text"],
                "summary_text": record["summary_text"]
            })

    print("Clean dataset saved successfully!")



def write_audit_log(total_records, valid_records, invalid_records, log_path):

    log_path = Path(log_path)

    # Create the folder if needed
    log_path.parent.mkdir(parents=True, exist_ok=True)

    total_valid = len(valid_records)
    total_invalid = len(invalid_records)

    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(log_path, "w", encoding="utf-8") as file:

        file.write("MALAYALAM SUMMARIZATION AUDIT LOG\n")
        file.write("=" * 40 + "\n")

        file.write(f"Date and time: {current_time}\n\n")

        file.write("DATASET SUMMARY\n")
        file.write("-" * 25 + "\n")

        file.write(f"Total records: {total_records}\n")
        file.write(f"Valid records: {total_valid}\n")
        file.write(f"Rejected records: {total_invalid}\n")

        if total_records > 0:
            valid_percentage = (total_valid / total_records) * 100
        else:
            valid_percentage = 0

        file.write(f"Valid percentage: {valid_percentage:.2f}%\n\n")

        file.write("REJECTED RECORDS\n")
        file.write("-" * 25 + "\n")

        for number, record in enumerate(invalid_records, start=1):

            file.write(f"\nRecord {number}\n")
            file.write(f"Domain: {record.get('domain', 'Unknown')}\n")
            file.write(f"Reason: {record.get('reason', 'Unknown')}\n")

            if "source_file" in record:
                file.write(f"Source file: {record['source_file']}\n")

            if "row_number" in record:
                file.write(f"Row number: {record['row_number']}\n")

    print("Audit log created successfully..!")

class MalayalamSummaryEvaluator:

    def __init__(self):
        self.df = None
        self.results = []

    def load_from_csv(self, file_path):
        self.df = pd.read_csv(file_path)

        print("Dataset loaded successfully!")
        print("Total records:", len(self.df))

        return self.df

    
    def score_extractive_sentences(self, top_k=2):

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if self.df is None:
            raise ValueError("Please load the dataset first")

        results = []

        for _, row in self.df.iterrows():

            source = row["source_text"]
            reference = row["summary_text"]

            # Split source text into individual sentences
            sentences = re.split(r"[.!?।]+", source)

            # Convert reference summary into a set of words
            reference_words = set(re.findall(r"\w+", reference.lower()))

            sentence_scores = []

            for index, sentence in enumerate(sentences):

                sentence = sentence.strip()

                if not sentence:
                    continue

                # Convert sentence into a set of words
                sentence_words = set(re.findall(r"\w+", sentence.lower()))

                if not sentence_words:
                    continue

                # Find common words between sentence and reference
                common_words = sentence_words.intersection(reference_words)

                # Calculate overlap score
                score = len(common_words) / len(sentence_words)

                sentence_scores.append({
                    "index": index,
                    "sentence": sentence,
                    "score": score
                })

            # Select the top K scoring sentences
            top_sentences = sorted(
                sentence_scores,
                key=lambda x: x["score"],
                reverse=True
            )[:top_k]

            # Restore original sentence order
            top_sentences.sort(key=lambda x: x["index"])

            extracted_summary = " ".join(
                item["sentence"] for item in top_sentences
            )

            results.append({
                "domain": row["domain"],
                "reference_summary": reference,
                "extracted_summary": extracted_summary,
                "selected_sentences": top_sentences
            })

        self.results = results
        return self.results


    def summary_report(self):

        if not self.results:
            raise ValueError(
                "No evaluation results found. Run score_extractive_sentences() first."
            )

        report_data = []

        for result in self.results:

            selected = result["selected_sentences"]

            if selected:
                average_score = sum(
                    sentence["score"] for sentence in selected
                ) / len(selected)
            else:
                average_score = 0

            report_data.append({
                "domain": result["domain"],
                "average_score": average_score,
                "selected_sentence_count": len(selected),
                "has_extracted_summary": bool(result["extracted_summary"])
            })

            report_df = pd.DataFrame(report_data)

         # Overall statistics
        total_documents = len(report_df)

        documents_with_summary = report_df[
            report_df["has_extracted_summary"]
        ]

        average_score = report_df["average_score"].mean()

        average_sentences = report_df[
            "selected_sentence_count"
        ].mean()

        print("\nMALAYALAM SUMMARIZATION EVALUATION REPORT")
        print("=" * 45)

        print("Total documents evaluated:", total_documents)

        print(
        "Documents with extracted summaries:",
        len(documents_with_summary)
        )

        print("Average sentence overlap score:", round(average_score, 4))

        print(
            "Average selected sentences per document:",
            round(average_sentences, 2)
        )

        # Domain-wise statistics
        domain_report = report_df.groupby("domain").agg(
            total_documents=("domain", "count"),
            average_score=("average_score", "mean"),
            average_selected_sentences=("selected_sentence_count", "mean")
        )

        print("\nDOMAIN-WISE EVALUATION")
        print("=" * 45)
        print(domain_report.round(4))

        return report_df, domain_report
