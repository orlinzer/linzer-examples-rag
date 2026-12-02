use std::error::Error;
use std::process::ExitCode;

use linzer_rag::eval::run_golden_evaluation;

const MIN_RECALL_AT_K: f32 = 0.85;
const MIN_MRR: f32 = 0.80;
const MIN_REFUSAL_ACCURACY: f32 = 1.0;

#[tokio::main]
async fn main() -> Result<ExitCode, Box<dyn Error>> {
    let report = run_golden_evaluation(3).await?;
    println!("{}", serde_json::to_string_pretty(&report)?);

    let passed = report.recall_at_k >= MIN_RECALL_AT_K
        && report.mrr >= MIN_MRR
        && report.refusal_accuracy >= MIN_REFUSAL_ACCURACY;

    if passed {
        eprintln!(
            "PASS: Recall@1={:.2}, Recall@{}={:.2}, MRR={:.2}, RefusalAccuracy={:.2}",
            report.recall_at_1, report.k, report.recall_at_k, report.mrr, report.refusal_accuracy
        );
        Ok(ExitCode::SUCCESS)
    } else {
        eprintln!(
            "FAIL: quality gate missed (Recall@{}={:.2}, MRR={:.2}, RefusalAccuracy={:.2})",
            report.k, report.recall_at_k, report.mrr, report.refusal_accuracy
        );
        Ok(ExitCode::FAILURE)
    }
}
