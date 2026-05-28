#ifndef VALIDATION_H
#define VALIDATION_H

#include "descriptive.h"
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <cstdint>
#include <climits>
#include <iostream>
#include <iomanip>

// ─────────────────────────────────────────────
//  Data Validation Module
//  Outlier detection, missing value checks,
//  normality test, range validation, audit trail
// ─────────────────────────────────────────────

namespace validation {

struct ValidationIssue {
    enum class Severity { INFO, WARNING, ERROR };
    Severity    severity;
    std::string field;
    std::string message;
    size_t      index;

    ValidationIssue(Severity sev, const std::string& f,
                    const std::string& msg, size_t idx = SIZE_MAX)
        : severity(sev), field(f), message(msg), index(idx) {}

    std::string severity_str() const {
        switch (severity) {
            case Severity::INFO:    return "INFO   ";
            case Severity::WARNING: return "WARNING";
            case Severity::ERROR:   return "ERROR  ";
        }
        return "";
    }
};

struct ValidationReport {
    std::string                  field_name;
    size_t                       n_total    = 0;
    size_t                       n_outliers = 0;
    size_t                       n_missing  = 0;   // NaN / inf count
    bool                         possibly_normal = false;
    std::vector<ValidationIssue> issues;
    std::vector<size_t>          outlier_indices;

    bool has_errors() const {
        for (auto& i : issues)
            if (i.severity == ValidationIssue::Severity::ERROR) return true;
        return false;
    }

    void print() const {
        std::cout << "\n  ── Validation: " << field_name << " ──\n";
        std::cout << "     n=" << n_total
                  << "  outliers=" << n_outliers
                  << "  missing=" << n_missing
                  << "  normal=" << (possibly_normal ? "yes" : "no") << "\n";
        for (auto& iss : issues) {
            std::cout << "     [" << iss.severity_str() << "] ";
            if (iss.index != SIZE_MAX) std::cout << "idx=" << iss.index << " ";
            std::cout << iss.message << "\n";
        }
        if (issues.empty()) std::cout << "     [INFO   ] All checks passed.\n";
    }
};

// IQR-based outlier detection (Tukey fences)
inline std::vector<size_t> detect_outliers_iqr(const std::vector<double>& v,
                                                  double k = 1.5) {
    double q1    = stats::percentile(v, 25.0);
    double q3    = stats::percentile(v, 75.0);
    double iq    = q3 - q1;
    double lower = q1 - k * iq;
    double upper = q3 + k * iq;
    std::vector<size_t> idx;
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i] < lower || v[i] > upper) idx.push_back(i);
    return idx;
}

// Z-score outlier detection
inline std::vector<size_t> detect_outliers_zscore(const std::vector<double>& v,
                                                    double threshold = 3.0) {
    double m = stats::mean(v), s = stats::stdev(v);
    std::vector<size_t> idx;
    if (s == 0.0) return idx;
    for (size_t i = 0; i < v.size(); ++i)
        if (std::fabs((v[i] - m) / s) > threshold) idx.push_back(i);
    return idx;
}

// Shapiro-Wilk approximation (D'Agostino-Pearson omnibus test)
// Tests H0: data is normally distributed
// Returns p-value; p > 0.05 → consistent with normality
inline double normality_pvalue(const std::vector<double>& v) {
    if (v.size() < 8) return 1.0; // too small to test
    double sk = stats::skewness(v);
    double kt = stats::kurtosis(v);
    size_t n  = v.size();
    // D'Agostino skewness statistic
    double mu_b1   = 0.0;
    double sigma_b1 = std::sqrt(6.0*(n-2.0)/((n+1.0)*(n+3.0)));
    double Z1 = (sk - mu_b1) / sigma_b1;
    // Anscombe-Glynn kurtosis statistic
    double mu_b2   = 3.0*(n-1.0)/(n+1.0);
    double var_b2  = 24.0*n*(n-2.0)*(n-3.0) / (std::pow(n+1.0,2.0)*(n+3.0)*(n+5.0));
    double Z2 = (kt - mu_b2) / std::sqrt(var_b2);
    // Combined K² statistic ~ chi-square(2)
    double K2 = Z1*Z1 + Z2*Z2;
    // p-value from chi-square(2): P = exp(-K2/2)
    return std::exp(-K2 / 2.0);
}

// Healthcare-specific range validators (configurable)
struct RangeSpec {
    std::string field;
    double lo, hi;           // physiologically plausible range
    bool   allow_negative = false;
};

static const std::vector<RangeSpec> HEALTHCARE_RANGES = {
    {"age",           0,   130},
    {"heart_rate",    20,  300},
    {"systolic_bp",   50,  300},
    {"diastolic_bp",  20,  200},
    {"temperature",   32,  44 },  // Celsius
    {"bmi",           10,  80 },
    {"glucose",       1,   50 },  // mmol/L
    {"cholesterol",   1,   20 },  // mmol/L
    {"hemoglobin",    3,   25 },  // g/dL
    {"oxygen_sat",    50,  100},  // %
};

inline ValidationReport validate(const std::vector<double>& v,
                                   const std::string& field_name,
                                   bool strict_healthcare = true) {
    ValidationReport rpt;
    rpt.field_name = field_name;
    rpt.n_total    = v.size();

    // Missing / infinite values
    for (size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i]) || std::isinf(v[i])) {
            ++rpt.n_missing;
            rpt.issues.push_back({ValidationIssue::Severity::ERROR,
                field_name, "Non-finite value detected", i});
        }
    }

    if (v.size() < 2) {
        rpt.issues.push_back({ValidationIssue::Severity::WARNING,
            field_name, "Sample size < 2; statistical analysis unreliable"});
        return rpt;
    }

    // Healthcare range check
    if (strict_healthcare) {
        for (const auto& spec : HEALTHCARE_RANGES) {
            if (field_name.find(spec.field) != std::string::npos) {
                for (size_t i = 0; i < v.size(); ++i) {
                    if (v[i] < spec.lo || v[i] > spec.hi) {
                        rpt.issues.push_back({ValidationIssue::Severity::WARNING,
                            field_name,
                            "Value " + std::to_string(v[i]) +
                            " outside plausible range [" +
                            std::to_string(spec.lo) + ", " +
                            std::to_string(spec.hi) + "]", i});
                    }
                }
                break;
            }
        }
    }

    // Outlier detection (IQR)
    auto out_idx = detect_outliers_iqr(v, 1.5);
    rpt.outlier_indices = out_idx;
    rpt.n_outliers      = out_idx.size();
    for (size_t idx : out_idx) {
        rpt.issues.push_back({ValidationIssue::Severity::WARNING,
            field_name,
            "IQR outlier: value=" + std::to_string(v[idx]), idx});
    }

    // Normality
    double np = normality_pvalue(v);
    rpt.possibly_normal = (np > 0.05);
    if (!rpt.possibly_normal && v.size() >= 8) {
        rpt.issues.push_back({ValidationIssue::Severity::INFO,
            field_name,
            "Data may not be normally distributed (p=" +
            std::to_string(np).substr(0,6) + "). Consider non-parametric tests."});
    }

    // Small sample warning
    if (v.size() < 30) {
        rpt.issues.push_back({ValidationIssue::Severity::INFO,
            field_name,
            "Small sample (n=" + std::to_string(v.size()) +
            "). Results should be interpreted cautiously."});
    }

    return rpt;
}

} // namespace validation

#endif // VALIDATION_H
