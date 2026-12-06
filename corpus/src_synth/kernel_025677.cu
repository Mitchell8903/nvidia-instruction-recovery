// task: Apply lookup table for arbitrary mapping (float to float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* lookup_table, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Bounds check for the lookup table index
    if (input[idx] < 0.0f || input[idx] > 1.0f) {
        output[idx] = -1.0f; // Indicate invalid input
        return;
    }

    int table_idx = static_cast<int>(input[idx] * 256.0f); // Assuming lookup table has 257 entries for [0, 1]

    // Bounds check for the lookup table access
    if (table_idx < 0 || table_idx >= 257) {
        output[idx] = -1.0f; // Indicate invalid input
        return;
    }

    // Remove __syncthreads() to introduce race
    output[idx] = lookup_table[table_idx]; // Race condition here

    // Introduce potential race with a thread reading before write is complete
}
