#include "descriptive.h"
#include "inferential.h"
#include "validation.h"
#include "dataset.h"
#include <iostream>
#include <cassert>
#include <cmath>

int passed = 0, failed = 0;

#define TEST(name, expr) \
    do { if (expr) { ++passed; std::cout << "  [PASS] " << name << "\n"; } \
         else { ++failed; std::cout << "  [FAIL] " << name << "\n"; } } while(0)

#define NEAR(a, b, eps) (std::fabs((a)-(b)) < (eps))

void test_descriptive() {
    std::cout << "\n── Descriptive Stats ──\n";
    std::vector<double> v = {2, 4, 4, 4, 5, 5, 7, 9};

    TEST("mean",     NEAR(stats::mean(v), 5.0, 1e-9));
    TEST("median",   NEAR(stats::median(v), 4.5, 1e-9));
    TEST("variance", NEAR(stats::variance(v, 1), 4.571428, 1e-4));
    TEST("stdev",    NEAR(stats::stdev(v, 1), 2.13809, 1e-4));
    TEST("range",    NEAR(stats::range(v), 7.0, 1e-9));
    TEST("q1",       NEAR(stats::percentile(v, 25), 4.0, 1e-4));
    TEST("q3",       NEAR(stats::percentile(v, 75), 5.5, 1e-4));
    TEST("iqr",      NEAR(stats::iqr(v), 1.5, 1e-4));

    std::vector<double> skew_right = {1,1,1,1,2,3,10,20};
    TEST("positive skew", stats::skewness(skew_right) > 0);

    std::vector<double> m = {3,3,3,5,7,7,7};
    auto modes = stats::mode(m);
    TEST("bimodal mode count", modes.size() == 2);

    // Empty vector throws
    bool threw = false;
    try { stats::mean({}); } catch (...) { threw = true; }
    TEST("empty throws", threw);
}

void test_inferential() {
    std::cout << "\n── Inferential Stats ──\n";

    // One-sample t-test: known mean=5
    std::vector<double> v = {4.8, 5.1, 4.9, 5.2, 5.0, 4.95, 5.05};
    auto r1 = stats::one_sample_ttest(v, 5.0);
    TEST("one-sample: H0 not rejected", !r1.significant);
    TEST("one-sample: p > 0.05", r1.p_value > 0.05);

    // Two-sample: clearly different groups
    std::vector<double> a = {10,11,10,12,11,10,11};
    std::vector<double> b = {20,21,20,22,21,20,21};
    auto r2 = stats::two_sample_ttest(a, b);
    TEST("two-sample: H0 rejected", r2.significant);
    TEST("two-sample: p < 0.05", r2.p_value < 0.05);
    TEST("two-sample: t < 0", r2.t_stat < 0);

    // Paired t-test: significant improvement
    std::vector<double> pre  = {150,145,160,155,148,162,158,152,167,143};
    std::vector<double> post = {138,135,146,141,139,148,142,145,151,138};
    auto r3 = stats::paired_ttest(pre, post);
    TEST("paired: significant", r3.significant);

    // Confidence interval
    auto ci = stats::confidence_interval(v, 0.95);
    TEST("CI: lower < mean", ci.lower < ci.center);
    TEST("CI: upper > mean", ci.upper > ci.center);
    TEST("CI: contains 5.0", ci.lower < 5.0 && ci.upper > 5.0);

    // Pearson correlation: perfect positive
    std::vector<double> x = {1,2,3,4,5};
    std::vector<double> y = {2,4,6,8,10};
    auto cr = stats::pearson_correlation(x, y);
    TEST("perfect r=1.0",     NEAR(cr.r, 1.0, 1e-6));
    TEST("r2=1.0",            NEAR(cr.r_squared, 1.0, 1e-6));
    TEST("strength=very strong", cr.strength == "very strong");

    // Pearson: negative correlation
    std::vector<double> yn = {10,8,6,4,2};
    auto crn = stats::pearson_correlation(x, yn);
    TEST("negative r", crn.r < 0);
    TEST("negative direction", crn.direction == "negative");

    // Spearman
    auto sr = stats::spearman_correlation(x, y);
    TEST("spearman r=1", NEAR(sr.r, 1.0, 1e-6));

    // Cohen's d
    double d = stats::cohens_d(b, a);
    TEST("cohens_d > 0", d > 0);

    // t_pvalue sanity: large t → small p
    double p_large = stats::t_pvalue(10.0, 30);
    double p_small = stats::t_pvalue(0.5, 30);
    TEST("large t → small p", p_large < p_small);
    TEST("p in [0,1]", p_large >= 0 && p_small <= 1.0);
}

void test_validation() {
    std::cout << "\n── Validation ──\n";

    std::vector<double> clean = {120,125,130,118,122,128,115,132,119,124};
    auto rpt = validation::validate(clean, "systolic_bp", true);
    TEST("clean data: no errors", !rpt.has_errors());

    // Outlier detection IQR
    std::vector<double> with_outlier = {10,11,10,12,11,10,11,12,100};
    auto out = validation::detect_outliers_iqr(with_outlier);
    TEST("IQR detects outlier", !out.empty());
    TEST("outlier is last idx", out.back() == 8);

    // Z-score
    auto zout = validation::detect_outliers_zscore(with_outlier, 2.5);
    TEST("z-score detects outlier", !zout.empty());

    // Range violation
    std::vector<double> bad_bp = {120, 400, 125}; // 400 out of range
    auto rpt2 = validation::validate(bad_bp, "systolic_bp", true);
    bool has_range_warn = false;
    for (auto& iss : rpt2.issues)
        if (iss.message.find("plausible range") != std::string::npos)
            has_range_warn = true;
    TEST("range violation detected", has_range_warn);

    // NaN detection
    std::vector<double> with_nan = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0};
    auto rpt3 = validation::validate(with_nan, "test", false);
    TEST("NaN detected", rpt3.n_missing > 0);
    TEST("NaN flagged as error", rpt3.has_errors());
}

void test_dataset() {
    std::cout << "\n── Dataset ──\n";

    auto df = dataset::make_clinical_trial_data(50, 1);
    TEST("50 rows",         df.n_rows == 50);
    TEST("has age",         df.has("age"));
    TEST("has treatment",   df.has("treatment"));
    TEST("has systolic_pre",df.has("systolic_pre"));

    // Group split
    auto [ctrl, treat] = dataset::split_by_group(df, "systolic_pre", "treatment");
    TEST("split sizes sum", ctrl.size() + treat.size() == 50);
    TEST("treat size ~25",  treat.size() >= 20 && treat.size() <= 30);

    // Column out of range throws
    bool threw = false;
    try { df["nonexistent"]; } catch (...) { threw = true; }
    TEST("bad column throws", threw);
}

int main() {
    std::cout << "═══════════════════════════════════════════════\n";
    std::cout << "  Healthcare Stats Toolkit — Unit Tests        \n";
    std::cout << "═══════════════════════════════════════════════\n";

    test_descriptive();
    test_inferential();
    test_validation();
    test_dataset();

    std::cout << "\n───────────────────────────────────────────────\n";
    std::cout << "  Results: " << passed << " passed, " << failed << " failed\n";
    std::cout << "───────────────────────────────────────────────\n\n";
    return failed == 0 ? 0 : 1;
}
