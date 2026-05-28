#ifndef REPORT_H
#define REPORT_H

#include "descriptive.h"
#include "inferential.h"
#include "validation.h"
#include "dataset.h"
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <sstream>

// ─────────────────────────────────────────────
//  Automated Report Generator
//  Formats descriptive stats, inference results,
//  validation findings into structured console reports
// ─────────────────────────────────────────────

namespace report {

const int WIDTH = 64;

inline void section(const std::string& title) {
    std::string bar(WIDTH, '=');
    std::cout << "\n" << bar << "\n";
    std::cout << "  " << title << "\n";
    std::cout << bar << "\n";
}

inline void subsection(const std::string& title) {
    std::cout << "\n  ── " << title << " ──\n";
}

inline void kv(const std::string& key, double val,
               const std::string& unit = "", int prec = 4) {
    std::cout << "  " << std::left  << std::setw(24) << key
              << std::right << std::fixed << std::setprecision(prec) << val;
    if (!unit.empty()) std::cout << "  " << unit;
    std::cout << "\n";
}

inline void kv_str(const std::string& key, const std::string& val) {
    std::cout << "  " << std::left << std::setw(24) << key << val << "\n";
}

// ── Descriptive stats block ───────────────────
inline void print_descriptive(const stats::DescriptiveStats& ds,
                                const std::string& field) {
    subsection("Descriptive Statistics: " + field);
    kv("n",          static_cast<double>(ds.n), "", 0);
    kv("mean",       ds.mean);
    kv("median",     ds.median);
    kv("std dev",    ds.stdev);
    kv("variance",   ds.variance);
    kv("min",        ds.min);
    kv("max",        ds.max);
    kv("range",      ds.range);
    kv("Q1",         ds.q1);
    kv("Q3",         ds.q3);
    kv("IQR",        ds.iqr);
    kv("skewness",   ds.skewness);
    kv("kurtosis",   ds.kurtosis);
    kv("CV (%)",     ds.cv);

    // Interpretation
    std::string skew_desc = std::fabs(ds.skewness) < 0.5 ? "approx. symmetric"
                          : (ds.skewness > 0 ? "right-skewed" : "left-skewed");
    kv_str("distribution",   skew_desc);
}

// ── T-test result block ───────────────────────
inline void print_ttest(const stats::TTestResult& r, const std::string& label) {
    subsection(label);
    kv("t-statistic", r.t_stat);
    kv("p-value",     r.p_value, r.p_value < 0.001 ? "***" :
                                  r.p_value < 0.01  ? "**"  :
                                  r.p_value < 0.05  ? "*"   : "ns");
    kv("degrees of freedom", r.df, "", 1);
    kv("mean (group 1)",  r.mean1);
    kv("mean (group 2)",  r.mean2);
    kv("mean difference", r.mean_diff);
    kv_str("result", r.interpretation);
}

// ── Confidence interval block ─────────────────
inline void print_ci(const stats::ConfidenceInterval& ci,
                      const std::string& field) {
    subsection("Confidence Interval: " + field);
    std::cout << "  " << static_cast<int>(ci.confidence_level * 100) << "% CI: ["
              << std::fixed << std::setprecision(4)
              << ci.lower << ", " << ci.upper << "]"
              << "  (center=" << ci.center
              << ", margin=±" << ci.margin << ")\n";
}

// ── Correlation block ─────────────────────────
inline void print_correlation(const stats::CorrelationResult& cr,
                                const std::string& x, const std::string& y) {
    subsection("Correlation: " + x + " × " + y);
    kv("Pearson r",  cr.r);
    kv("R²",         cr.r_squared);
    kv("t-statistic", cr.t_stat);
    kv("p-value",    cr.p_value, cr.p_value < 0.05 ? "(significant)" : "(not significant)");
    kv_str("strength",  cr.strength + " " + cr.direction);
}

// ── Full clinical trial report ────────────────
inline void full_clinical_report(const dataset::DataFrame& df) {
    section("HEALTHCARE STATISTICAL ANALYSIS REPORT");
    std::cout << "  Dataset: " << df.n_rows << " patients, "
              << df.col_order.size() << " variables\n";

    // ── 1. Validation ─────────────────────────
    section("1. DATA VALIDATION");
    for (const auto& col : {"age","bmi","systolic_pre","diastolic_pre",
                             "heart_rate","cholesterol","glucose_pre"}) {
        if (df.has(col)) {
            auto rpt = validation::validate(df[col], col, true);
            rpt.print();
        }
    }

    // ── 2. Descriptive stats per variable ─────
    section("2. DESCRIPTIVE STATISTICS");
    for (const auto& col : df.col_order) {
        if (col == "treatment" || col == "sex") continue;
        print_descriptive(stats::describe(df[col]), col);
    }

    // ── 3. Group comparison (treatment vs control)
    section("3. TREATMENT EFFICACY ANALYSIS");

    struct Analysis {
        std::string pre_col, post_col, label;
    };
    std::vector<Analysis> analyses = {
        {"systolic_pre",  "systolic_post",  "Systolic BP (mmHg)"},
        {"diastolic_pre", "diastolic_post", "Diastolic BP (mmHg)"},
        {"glucose_pre",   "glucose_post",   "Glucose (mmol/L)"},
    };

    for (const auto& a : analyses) {
        if (!df.has(a.pre_col) || !df.has(a.post_col)) continue;

        subsection(a.label + " — Paired Pre/Post");
        auto [ctrl_pre,  treat_pre]  = dataset::split_by_group(df, a.pre_col,  "treatment");
        auto [ctrl_post, treat_post] = dataset::split_by_group(df, a.post_col, "treatment");

        // Paired t-test within treatment group
        auto paired = stats::paired_ttest(treat_pre, treat_post);
        print_ttest(paired, "Treatment group: paired t-test (pre vs post)");

        // Independent t-test: treatment vs control post values
        auto indep = stats::two_sample_ttest(treat_post, ctrl_post);
        print_ttest(indep,  "Post-treatment: independent t-test (treatment vs control)");

        // Cohen's d
        double d = stats::cohens_d(treat_post, ctrl_post);
        std::string effect = std::fabs(d) < 0.2 ? "trivial"
                           : std::fabs(d) < 0.5 ? "small"
                           : std::fabs(d) < 0.8 ? "medium" : "large";
        std::cout << "  Cohen's d: " << std::fixed << std::setprecision(4) << d
                  << "  (" << effect << " effect)\n";

        // 95% CI for treatment group improvement
        std::vector<double> improvements(treat_pre.size());
        for (size_t i = 0; i < treat_pre.size(); ++i)
            improvements[i] = treat_pre[i] - treat_post[i];
        auto ci = stats::confidence_interval(improvements, 0.95);
        print_ci(ci, a.label + " improvement");
    }

    // ── 4. Correlations ───────────────────────
    section("4. CORRELATION ANALYSIS");
    struct CorrPair { std::string x, y; };
    std::vector<CorrPair> pairs = {
        {"age",      "systolic_pre"},
        {"bmi",      "systolic_pre"},
        {"bmi",      "glucose_pre"},
        {"age",      "cholesterol"},
        {"heart_rate","systolic_pre"},
    };
    for (const auto& p : pairs) {
        if (df.has(p.x) && df.has(p.y)) {
            auto cr = stats::pearson_correlation(df[p.x], df[p.y]);
            print_correlation(cr, p.x, p.y);
        }
    }

    // ── 5. Summary ────────────────────────────
    section("5. CLINICAL SUMMARY");
    std::cout << "  Significance codes: *** p<0.001  ** p<0.01  * p<0.05  ns p>=0.05\n";
    std::cout << "  All tests use alpha = 0.05 (two-tailed).\n";
    std::cout << "  Welch's t-test used for independent samples (unequal variances).\n";
    std::cout << "  Effect sizes: Cohen's d  small=0.2  medium=0.5  large=0.8\n\n";
}

} // namespace report

#endif // REPORT_H
