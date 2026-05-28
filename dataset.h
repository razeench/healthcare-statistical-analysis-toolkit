#ifndef DATASET_H
#define DATASET_H

#include <vector>
#include <string>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <random>
#include <algorithm>
#include <cmath>

// ─────────────────────────────────────────────
//  Dataset Module
//  Column-oriented healthcare data store,
//  CSV loader, synthetic dataset generator
// ─────────────────────────────────────────────

namespace dataset {

// Column-oriented data frame (maps field → vector of values)
struct DataFrame {
    std::unordered_map<std::string, std::vector<double>> columns;
    std::vector<std::string> col_order;   // preserve insertion order
    size_t n_rows = 0;

    void add_column(const std::string& name, std::vector<double> data) {
        if (n_rows == 0) n_rows = data.size();
        else if (data.size() != n_rows)
            throw std::invalid_argument("add_column: row count mismatch for '" + name + "'");
        col_order.push_back(name);
        columns[name] = std::move(data);
    }

    const std::vector<double>& operator[](const std::string& col) const {
        auto it = columns.find(col);
        if (it == columns.end()) throw std::out_of_range("Column not found: " + col);
        return it->second;
    }

    bool has(const std::string& col) const { return columns.count(col) > 0; }

    void print_head(size_t n = 5) const {
        n = std::min(n, n_rows);
        std::cout << "\n  DataFrame (" << n_rows << " rows × "
                  << col_order.size() << " cols)\n";
        // Header
        std::cout << "  ";
        for (const auto& c : col_order) std::cout << std::setw(14) << c;
        std::cout << "\n  " << std::string(col_order.size()*14, '-') << "\n";
        for (size_t i = 0; i < n; ++i) {
            std::cout << "  ";
            for (const auto& c : col_order)
                std::cout << std::setw(14) << std::fixed
                          << std::setprecision(2) << columns.at(c)[i];
            std::cout << "\n";
        }
        if (n < n_rows) std::cout << "  ... (" << n_rows - n << " more rows)\n";
        std::cout << "\n";
    }
};

// Load CSV; first row = header, all data columns must be numeric
inline DataFrame load_csv(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) throw std::runtime_error("Cannot open: " + path);

    DataFrame df;
    std::string line;

    // Parse header
    std::getline(file, line);
    std::vector<std::string> headers;
    std::istringstream hss(line);
    std::string tok;
    while (std::getline(hss, tok, ',')) {
        // trim whitespace
        tok.erase(0, tok.find_first_not_of(" \t\r"));
        tok.erase(tok.find_last_not_of(" \t\r") + 1);
        headers.push_back(tok);
    }

    std::vector<std::vector<double>> cols(headers.size());

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::istringstream rss(line);
        std::string cell;
        size_t col = 0;
        while (std::getline(rss, cell, ',') && col < headers.size()) {
            try { cols[col].push_back(std::stod(cell)); }
            catch (...) { cols[col].push_back(std::numeric_limits<double>::quiet_NaN()); }
            ++col;
        }
    }

    for (size_t i = 0; i < headers.size(); ++i)
        df.add_column(headers[i], cols[i]);

    return df;
}

// ── Synthetic Healthcare Dataset ─────────────
// Simulates a realistic clinical trial cohort:
// treatment vs control group, pre/post measurements
inline DataFrame make_clinical_trial_data(size_t n = 100, unsigned seed = 42) {
    std::mt19937 rng(seed);
    auto normal  = [&](double mu, double sd) {
        return std::normal_distribution<double>(mu, sd)(rng);
    };
    auto uniform = [&](double lo, double hi) {
        return std::uniform_real_distribution<double>(lo, hi)(rng);
    };

    std::vector<double> age, bmi, systolic_pre, systolic_post,
                        diastolic_pre, diastolic_post,
                        glucose_pre, glucose_post,
                        heart_rate, cholesterol,
                        treatment, sex;

    for (size_t i = 0; i < n; ++i) {
        bool treated = (i % 2 == 0);
        double a   = std::clamp(normal(52, 12), 18.0, 85.0);
        double b   = std::clamp(normal(27, 4),  16.0, 50.0);
        double sbp = std::clamp(normal(145, 15), 90.0, 200.0);
        double dbp = std::clamp(normal(90,  10), 50.0, 130.0);
        double glc = std::clamp(normal(6.5, 1.2), 3.5, 15.0);
        double hr  = std::clamp(normal(75,  12),  45.0, 120.0);
        double cho = std::clamp(normal(5.5, 1.0),  2.0, 10.0);

        // Treatment effect: reduce SBP by ~12, DBP by ~6, glucose by ~0.8
        double effect_sbp  = treated ? std::clamp(normal(12, 4), 0.0, 25.0) : normal(1, 3);
        double effect_dbp  = treated ? std::clamp(normal(6,  3), 0.0, 15.0) : normal(0, 2);
        double effect_glc  = treated ? std::clamp(normal(0.8, 0.3), 0.0, 2.0) : normal(0, 0.2);

        age.push_back(a);
        bmi.push_back(b);
        systolic_pre.push_back(sbp);
        systolic_post.push_back(std::max(80.0, sbp - effect_sbp));
        diastolic_pre.push_back(dbp);
        diastolic_post.push_back(std::max(40.0, dbp - effect_dbp));
        glucose_pre.push_back(glc);
        glucose_post.push_back(std::max(3.0, glc - effect_glc));
        heart_rate.push_back(hr);
        cholesterol.push_back(cho);
        treatment.push_back(treated ? 1.0 : 0.0);
        sex.push_back(uniform(0,1) > 0.48 ? 1.0 : 0.0);
    }

    DataFrame df;
    df.add_column("age",            age);
    df.add_column("sex",            sex);
    df.add_column("bmi",            bmi);
    df.add_column("treatment",      treatment);
    df.add_column("heart_rate",     heart_rate);
    df.add_column("cholesterol",    cholesterol);
    df.add_column("systolic_pre",   systolic_pre);
    df.add_column("systolic_post",  systolic_post);
    df.add_column("diastolic_pre",  diastolic_pre);
    df.add_column("diastolic_post", diastolic_post);
    df.add_column("glucose_pre",    glucose_pre);
    df.add_column("glucose_post",   glucose_post);
    return df;
}

// Split DataFrame column into two groups by binary indicator
inline std::pair<std::vector<double>, std::vector<double>>
split_by_group(const DataFrame& df, const std::string& col, const std::string& group_col) {
    const auto& vals   = df[col];
    const auto& groups = df[group_col];
    std::vector<double> g0, g1;
    for (size_t i = 0; i < vals.size(); ++i)
        (groups[i] > 0.5 ? g1 : g0).push_back(vals[i]);
    return {g0, g1};
}

} // namespace dataset

#endif // DATASET_H
