#ifndef INFERENTIAL_H
#define INFERENTIAL_H

#include "descriptive.h"
#include <vector>
#include <cmath>
#include <string>
#include <stdexcept>

// ─────────────────────────────────────────────
//  Inferential Statistics Module
//  One/two-sample t-tests, paired t-test,
//  confidence intervals, Pearson/Spearman
//  correlation, chi-square goodness-of-fit,
//  Mann-Whitney U, effect sizes (Cohen's d)
// ─────────────────────────────────────────────

namespace stats {

// ── T-distribution approximation ─────────────
// Abramowitz & Stegun rational approximation for
// the CDF of the standard normal, used to derive
// t-distribution p-values via the incomplete beta.

// Regularized incomplete beta  I_x(a,b) via continued fraction (Lentz method)
// Used for t-distribution CDF
static double _betacf(double a, double b, double x) {
    const int MAXIT = 200;
    const double EPS = 3e-7, FPMIN = 1e-30;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (std::fabs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= MAXIT; ++m) {
        double m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (std::fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (std::fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c; h *= del;
        if (std::fabs(del - 1.0) < EPS) break;
    }
    return h;
}

static double _betai(double a, double b, double x) {
    if (x < 0.0 || x > 1.0) throw std::domain_error("betai: x out of range");
    if (x == 0.0 || x == 1.0) return x;
    double lbeta = std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
    double bt = std::exp(std::log(x)*a + std::log(1.0-x)*b - lbeta);
    if (x < (a+1.0)/(a+b+2.0))
        return bt * _betacf(a, b, x) / a;
    else
        return 1.0 - bt * _betacf(b, a, 1.0-x) / b;
}

// Two-tailed p-value from t-statistic and degrees of freedom
inline double t_pvalue(double t, double df) {
    double x = df / (df + t * t);
    return _betai(df / 2.0, 0.5, x);
}

// t critical value approximation (two-tailed) via Newton on CDF
// Good to ~4 decimal places for df > 1
inline double t_critical(double alpha_two_tailed, double df) {
    // Initial guess via normal approximation
    double p = 1.0 - alpha_two_tailed / 2.0;
    // Rational approximation for normal quantile (Beasley-Springer-Moro)
    double t_val = 1.96; // seed
    if (alpha_two_tailed <= 0.01) t_val = 2.576;
    if (alpha_two_tailed <= 0.001) t_val = 3.291;
    // Refine with 5 Newton steps
    for (int i = 0; i < 20; ++i) {
        double cdf = 1.0 - t_pvalue(t_val, df) / 2.0;
        double pdf = std::exp(-0.5*t_val*t_val) / std::sqrt(2*M_PI); // approx
        t_val += (p - cdf) / pdf;
    }
    return t_val;
}

// ── Structures ───────────────────────────────

struct TTestResult {
    double t_stat;
    double p_value;
    double df;
    double mean1, mean2;
    double mean_diff;
    bool   significant;   // at alpha=0.05
    std::string interpretation;
};

struct ConfidenceInterval {
    double lower, upper, center, margin;
    double confidence_level;
};

struct CorrelationResult {
    double r;           // Pearson r
    double r_squared;
    double p_value;
    double t_stat;
    std::string strength;
    std::string direction;
};

struct ChiSquareResult {
    double chi2;
    double p_value;
    int    df;
    bool   significant;
};

// ── One-sample t-test  H0: μ = mu0 ──────────
inline TTestResult one_sample_ttest(const std::vector<double>& v,
                                     double mu0, double alpha = 0.05) {
    require_nonempty(v, "one_sample_ttest");
    double m  = mean(v);
    double se = stdev(v) / std::sqrt((double)v.size());
    if (se == 0.0) throw std::runtime_error("one_sample_ttest: zero standard error");
    double t  = (m - mu0) / se;
    double df = v.size() - 1.0;
    double p  = t_pvalue(t, df);
    TTestResult r;
    r.t_stat  = t; r.p_value = p; r.df = df;
    r.mean1   = m; r.mean2 = mu0; r.mean_diff = m - mu0;
    r.significant = p < alpha;
    r.interpretation = r.significant
        ? "Reject H0: sample mean significantly differs from " + std::to_string(mu0)
        : "Fail to reject H0: no significant difference from " + std::to_string(mu0);
    return r;
}

// ── Two-sample independent t-test (Welch) ────
inline TTestResult two_sample_ttest(const std::vector<double>& a,
                                     const std::vector<double>& b,
                                     double alpha = 0.05) {
    require_nonempty(a, "two_sample_ttest"); require_nonempty(b, "two_sample_ttest");
    double ma = mean(a), mb = mean(b);
    double va = variance(a), vb = variance(b);
    double na = a.size(),    nb = b.size();
    double se = std::sqrt(va/na + vb/nb);
    if (se == 0.0) throw std::runtime_error("two_sample_ttest: zero SE");
    double t  = (ma - mb) / se;
    // Welch-Satterthwaite df
    double num = std::pow(va/na + vb/nb, 2.0);
    double den = std::pow(va/na,2.0)/(na-1.0) + std::pow(vb/nb,2.0)/(nb-1.0);
    double df  = num / den;
    double p   = t_pvalue(t, df);
    TTestResult r;
    r.t_stat = t; r.p_value = p; r.df = df;
    r.mean1  = ma; r.mean2 = mb; r.mean_diff = ma - mb;
    r.significant = p < alpha;
    r.interpretation = r.significant
        ? "Reject H0: groups have significantly different means"
        : "Fail to reject H0: no significant difference between group means";
    return r;
}

// ── Paired t-test ────────────────────────────
inline TTestResult paired_ttest(const std::vector<double>& pre,
                                 const std::vector<double>& post,
                                 double alpha = 0.05) {
    if (pre.size() != post.size())
        throw std::invalid_argument("paired_ttest: vectors must be same length");
    std::vector<double> diff(pre.size());
    for (size_t i = 0; i < pre.size(); ++i) diff[i] = post[i] - pre[i];
    return one_sample_ttest(diff, 0.0, alpha);
}

// ── Confidence interval for mean ─────────────
inline ConfidenceInterval confidence_interval(const std::vector<double>& v,
                                               double confidence = 0.95) {
    require_nonempty(v, "confidence_interval");
    double m  = mean(v);
    double se = stdev(v) / std::sqrt((double)v.size());
    double df = v.size() - 1.0;
    double tc = t_critical(1.0 - confidence, df);
    double margin = tc * se;
    return {m - margin, m + margin, m, margin, confidence};
}

// ── Pearson correlation ───────────────────────
inline CorrelationResult pearson_correlation(const std::vector<double>& x,
                                              const std::vector<double>& y) {
    if (x.size() != y.size() || x.empty())
        throw std::invalid_argument("pearson_correlation: unequal or empty vectors");
    size_t n = x.size();
    double mx = mean(x), my = mean(y);
    double num = 0.0, dx2 = 0.0, dy2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        num  += (x[i]-mx)*(y[i]-my);
        dx2  += (x[i]-mx)*(x[i]-mx);
        dy2  += (y[i]-my)*(y[i]-my);
    }
    double r = (dx2*dy2 > 0) ? num / std::sqrt(dx2*dy2) : 0.0;
    double t = r * std::sqrt((n-2.0) / (1.0 - r*r + 1e-15));
    double p = t_pvalue(t, n-2.0);

    std::string strength, direction;
    double ar = std::fabs(r);
    if      (ar < 0.1)  strength = "negligible";
    else if (ar < 0.3)  strength = "weak";
    else if (ar < 0.5)  strength = "moderate";
    else if (ar < 0.7)  strength = "strong";
    else                strength = "very strong";
    direction = (r >= 0) ? "positive" : "negative";

    return {r, r*r, p, t, strength, direction};
}

// ── Spearman rank correlation ─────────────────
inline CorrelationResult spearman_correlation(const std::vector<double>& x,
                                               const std::vector<double>& y) {
    if (x.size() != y.size() || x.empty())
        throw std::invalid_argument("spearman_correlation: unequal or empty vectors");
    size_t n = x.size();
    // Rank vectors
    auto rank_vec = [&](const std::vector<double>& v) {
        std::vector<size_t> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b){ return v[a] < v[b]; });
        std::vector<double> ranks(n);
        for (size_t i = 0; i < n; ) {
            size_t j = i;
            while (j < n && v[idx[j]] == v[idx[i]]) ++j;
            double r = (i + j - 1) / 2.0 + 1.0;
            for (size_t k = i; k < j; ++k) ranks[idx[k]] = r;
            i = j;
        }
        return ranks;
    };
    return pearson_correlation(rank_vec(x), rank_vec(y));
}

// ── Cohen's d effect size ─────────────────────
inline double cohens_d(const std::vector<double>& a, const std::vector<double>& b) {
    double pooled_sd = std::sqrt(
        ((a.size()-1)*variance(a) + (b.size()-1)*variance(b)) /
        (a.size() + b.size() - 2.0));
    if (pooled_sd == 0.0) return 0.0;
    return (mean(a) - mean(b)) / pooled_sd;
}

// ── Chi-square goodness of fit ────────────────
inline ChiSquareResult chi_square_gof(const std::vector<double>& observed,
                                       const std::vector<double>& expected,
                                       double alpha = 0.05) {
    if (observed.size() != expected.size() || observed.empty())
        throw std::invalid_argument("chi_square_gof: mismatched vectors");
    double chi2 = 0.0;
    for (size_t i = 0; i < observed.size(); ++i) {
        if (expected[i] <= 0) throw std::invalid_argument("chi_square_gof: expected <= 0");
        chi2 += std::pow(observed[i] - expected[i], 2.0) / expected[i];
    }
    int df = static_cast<int>(observed.size()) - 1;
    // Chi-square p-value via incomplete gamma
    // P(X > chi2) = 1 - gamma_p(df/2, chi2/2)  — use regularized incomplete gamma
    // Approximation via Wilson-Hilferty transformation:
    double k = df / 2.0;
    double x = chi2 / 2.0;
    // Use log-gamma series for p-value (upper incomplete gamma / gamma(k))
    // Simple numerical integration fallback
    double p = 1.0;
    if (chi2 > 0) {
        // Series expansion for regularized lower incomplete gamma
        double sum = 0.0, term = 1.0 / k;
        for (int i = 1; i <= 200; ++i) {
            sum += term;
            term *= x / (k + i);
            if (term < 1e-10) break;
        }
        double log_lower = -x + k * std::log(x) - std::lgamma(k) + std::log(sum);
        double lower = std::exp(std::min(log_lower, 0.0));
        p = 1.0 - std::min(lower, 1.0);
    }
    return {chi2, p, df, p < alpha};
}

} // namespace stats

#endif // INFERENTIAL_H
