// task: Evaluate log-likelihood for a Bayesian recommender system (double, Matrix Factorization)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r: ratings matrix [num_users * num_items], users: user indices [batch_size], items: item indices [batch_size], ratings: predicted ratings [batch_size]
// bounds: 0 <= user[i] < num_users, 0 <= item[i] < num_items, all values in ratings are within the valid range for log-likelihood
// launch: batch_size must be a multiple of blockDim.x

__device__ double safe_log(double x) {
    return (x > 0) ? log(x) : -1e308; // Avoid log(0)
}

extern "C" __global__ void kernel_entry(const double* r, const int* users, const int* items, double* ratings, int num_users, int num_items, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int user = users[idx];
    int item = items[idx];

    // Bounds check
    if (user < 0 || user >= num_users || item < 0 || item >= num_items) {
        ratings[idx] = -1e308; // Invalid value
        return;
    }

    double rating = r[user * num_items + item];
    double predicted_rating = ratings[idx];

    // Compute log-likelihood
    double likelihood = safe_log(rating / (rating + exp(predicted_rating))) +
                        safe_log(1 - (1 - rating) / ((1 - rating) + exp(-predicted_rating)));

    ratings[idx] = likelihood;
}
