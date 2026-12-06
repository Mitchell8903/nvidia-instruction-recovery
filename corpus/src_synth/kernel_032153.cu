// task: Batch feature extraction from sales (int8, lookup table, texture memory).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sales_data: input sales data in int8_t format, shape [batch_size, num_features]
// bounds: batch_size > 0, num_features > 0, sales_data is properly aligned for access
// launch: grid-stride loop, block size must be 1 to avoid bank conflicts

extern "C" __global__ void kernel_entry(int8_t* sales_data, float* output, const int* lookup_table) {
    const int batch_size = 256; // Hardcoded for simplicity
    const int num_features = 32; // Hardcoded for simplicity
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= batch_size * num_features) {
        return;
    }

    const int feature_idx = idx % num_features;
    const int batch_idx = idx / num_features;

    // Load sales data with bounds check
    if (feature_idx < 0 || feature_idx >= num_features || batch_idx < 0 || batch_idx >= batch_size) {
        return;
    }

    int8_t sale_value = sales_data[idx];

    // Use lookup table with bounds check
    const int lookup_index = static_cast<int>(sale_value);
    if (lookup_index < 0 || lookup_index >= 256) { // Assuming the range of sale values is [-127, 127]
        return;
    }

    float extracted_feature = lookup_table[lookup_index];

    // Store output with bounds check
    if (feature_idx < 0 || feature_idx >= num_features || batch_idx < 0 || batch_idx >= batch_size) {
        return;
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Only half the threads will execute this

    output[idx] = extracted_feature;
}
