// task: Generate interaction terms (x_i * x_j) for float features.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float safe_access(float* data, int index) {
    return __ldg(&data[index]); // Use __ldg for better memory access on GPU
}

extern "C" __global__ void kernel_entry(float* features, float* interaction_terms, int num_features) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_features) return; // Bounds check

    for (int col = 0; col < num_features; ++col) {
        long long index = static_cast<long long>(row) * num_features + col;
        if (index >= num_features * num_features) break; // Bounds check
        interaction_terms[index] = safe_access(features, row) * safe_access(features, col);
    }
}
