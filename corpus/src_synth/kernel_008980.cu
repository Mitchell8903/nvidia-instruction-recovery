// task: Calculate entropy of a sequence window (float, Shannon entropy)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculate_entropy(const float* data, int n) {
    if (n == 0) return 0.0f;

    // Calculate the sum of probabilities
    float total_prob = 0.0f;
    for (int i = 0; i < n; ++i) {
        total_prob += data[i];
    }

    // Calculate the entropy
    float entropy = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (data[i] > 0) {
            entropy -= data[i] * log2(data[i]) / total_prob;
        }
    }

    return entropy;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int window_size, int n_windows) {
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= n_windows) return;

    // Calculate the start and end indices for the current window
    int start_idx = global_id * window_size;
    int end_idx = start_idx + window_size;

    // Swap the read and write to introduce a WAR race
    output[global_id] = calculate_entropy(&input[start_idx], window_size);
}
