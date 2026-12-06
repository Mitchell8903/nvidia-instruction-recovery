// task: K-Means: Estimate optimal K using Elbow method for float WCSS values
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* wcss - pointer to array of WCSS values, int n_points - number of data points, float* k_values - pointer to array of K values, int n_k - number of K values to consider
// bounds: n_points > 0, n_k > 1
// launch: grid stride loop, one block per data point, threads per block = 1

extern "C" __global__ void kernel_entry(float* wcss, int n_points, float* k_values, int n_k) {
    long long idx = blockIdx.x + threadIdx.x;
    if (idx >= n_points) return;

    for (int i = 0; i < n_k - 1; ++i) {
        float wcss_i = wcss[idx * (n_k - 1) + i];
        k_values[i] = static_cast<float>(i + 2); // Valid K value
        float wcss_ip1 = wcss[idx * (n_k - 1) + i + 1];
        if (wcss_i > wcss_ip1) {
            k_values[i] = 0.0f; // Invalid K value
        }
    }
}
