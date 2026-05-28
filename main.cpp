#include "report.h"
#include "dataset.h"
#include <iostream>

// ─────────────────────────────────────────────
//  Healthcare Statistical Analysis Toolkit
//  Main Driver
// ─────────────────────────────────────────────

int main() {
    std::cout << R"(
 ╔══════════════════════════════════════════════════════════════╗
 ║       Healthcare Statistical Analysis Toolkit               ║
 ║       Descriptive · Inferential · Validation · Reporting    ║
 ╚══════════════════════════════════════════════════════════════╝
)";

    // Try user-supplied CSV, fall back to synthetic data
    dataset::DataFrame df;
    try {
        df = dataset::load_csv("data/patients.csv");
        std::cout << "\n  Loaded data/patients.csv\n";
    } catch (...) {
        std::cout << "\n  Generating synthetic clinical trial dataset (n=100)...\n";
        df = dataset::make_clinical_trial_data(100, 42);
    }

    df.print_head(5);
    report::full_clinical_report(df);

    return 0;
}
