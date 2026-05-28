#ifndef DESCRIPTIVE_H
#define DESCRIPTIVE_H

#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

// ─────────────────────────────────────────────
//  Descriptive Statistics Module
//  Mean, median, mode, variance, std dev,
//  skewness, kurtosis, IQR, percentiles
// ─────────────────────────────────────────────

namespace stats {

inline void require_nonempty(const std::vector<double>& v, const std::string& fn) {
    if (v.empty()) throw std::invalid_argument(fn + ": empty dataset");
}

inline double mean(const std::vector<double>& v) {
    require_nonempty(v, "mean");
    return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
}

inline double median(std::vector<double> v) {
    require_nonempty(v, "median");
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 0) ? (v[n/2 - 1] + v[n/2]) / 2.0 : v[n/2];
}

inline std::vector<double> mode(const std::vector<double>& v) {
    require_nonempty(v, "mode");
    std::unordered_map<double,int> freq;
    for (double x : v) ++freq[x];
    int mx = std::max_element(freq.begin(), freq.end(),
        [](const auto& a, const auto& b){ return a.second < b.second; })->second;
    std::vector<double> modes;
    for (auto& [val, cnt] : freq) if (cnt == mx) modes.push_back(val);
    std::sort(modes.begin(), modes.end());
    return modes;
}

// Population variance (ddof=0), sample variance (ddof=1)
inline double variance(const std::vector<double>& v, int ddof = 1) {
    require_nonempty(v, "variance");
    if ((int)v.size() <= ddof) throw std::invalid_argument("variance: not enough data points");
    double m = mean(v);
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    return sq / (v.size() - ddof);
}

inline double stdev(const std::vector<double>& v, int ddof = 1) {
    return std::sqrt(variance(v, ddof));
}

inline double percentile(std::vector<double> v, double p) {
    require_nonempty(v, "percentile");
    if (p < 0.0 || p > 100.0) throw std::invalid_argument("percentile: p must be in [0,100]");
    std::sort(v.begin(), v.end());
    if (p == 0.0)   return v.front();
    if (p == 100.0) return v.back();
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(idx);
    double frac = idx - lo;
    return v[lo] + frac * (v[lo + 1] - v[lo]);
}

inline double iqr(const std::vector<double>& v) {
    return percentile(v, 75.0) - percentile(v, 25.0);
}

inline double range(const std::vector<double>& v) {
    require_nonempty(v, "range");
    auto [mn, mx] = std::minmax_element(v.begin(), v.end());
    return *mx - *mn;
}

// Pearson skewness (Fisher)
inline double skewness(const std::vector<double>& v) {
    require_nonempty(v, "skewness");
    double m = mean(v), s = stdev(v);
    if (s == 0.0) return 0.0;
    double sum = 0.0;
    for (double x : v) sum += std::pow((x - m) / s, 3.0);
    size_t n = v.size();
    return (n / ((n-1.0)*(n-2.0))) * sum;
}

// Excess kurtosis
inline double kurtosis(const std::vector<double>& v) {
    require_nonempty(v, "kurtosis");
    double m = mean(v), s = stdev(v);
    if (s == 0.0) return 0.0;
    double sum = 0.0;
    for (double x : v) sum += std::pow((x - m) / s, 4.0);
    size_t n = v.size();
    double k = (n*(n+1.0)) / ((n-1.0)*(n-2.0)*(n-3.0)) * sum;
    double correction = 3.0*(n-1.0)*(n-1.0) / ((n-2.0)*(n-3.0));
    return k - correction;
}

inline double coeff_variation(const std::vector<double>& v) {
    double m = mean(v);
    if (m == 0.0) throw std::runtime_error("coeff_variation: mean is zero");
    return (stdev(v) / m) * 100.0;
}

struct DescriptiveStats {
    double mean, median, variance, stdev;
    double min, max, range;
    double q1, q3, iqr;
    double skewness, kurtosis, cv;
    size_t n;
    std::vector<double> mode;
};

inline DescriptiveStats describe(const std::vector<double>& v) {
    require_nonempty(v, "describe");
    DescriptiveStats ds;
    ds.n        = v.size();
    ds.mean     = mean(v);
    ds.median   = median(v);
    ds.mode     = mode(v);
    ds.variance = variance(v);
    ds.stdev    = stdev(v);
    ds.min      = *std::min_element(v.begin(), v.end());
    ds.max      = *std::max_element(v.begin(), v.end());
    ds.range    = ds.max - ds.min;
    ds.q1       = percentile(v, 25.0);
    ds.q3       = percentile(v, 75.0);
    ds.iqr      = ds.q3 - ds.q1;
    ds.skewness = skewness(v);
    ds.kurtosis = kurtosis(v);
    ds.cv       = (ds.mean != 0.0) ? (ds.stdev / ds.mean) * 100.0 : 0.0;
    return ds;
}

} // namespace stats

#endif // DESCRIPTIVE_H
