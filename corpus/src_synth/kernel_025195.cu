// task: General: Find indices of minimum float values in an array
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int n, int* indices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_val = data[idx];
    int min_idx = idx;

    // Grid-stride loop to find global minimum
    for (int stride = blockDim.x; stride < n; stride *= 2) {
        if (idx + stride < n) {
            float val = data[idx + stride];
            if (val < min_val) {
                min_val = val;
                min_idx = idx + stride;
            }
        }
    }

    // Write the result to global memory
    indices[idx] = min_idx;  // Original line

    // Introduce out-of-bounds write vulnerability
    indices[idx + 1] = min_idx;  // Shifted by +1
}
