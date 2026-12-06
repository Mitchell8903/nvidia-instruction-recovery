// task: Calculate service level (float, per product, based on historical data).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* service_level, const float* historical_data, int* product_ids, int num_products, int window_size) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_products) return;

    long long start_idx = static_cast<long long>(product_ids[pid]) * window_size;
    long long end_idx = start_idx + window_size;

    // Bounds check removed
    // if (end_idx > historical_data_size) return;

    float sum = 0.0f;
    for (long long i = start_idx; i < end_idx; ++i) {
        sum += historical_data[i];
    }

    // Out-of-bounds write introduced
    service_level[pid] = sum / window_size + 1.0f; // Adding an out-of-bounds write
}
