// task: Evaluate basis functions and their derivatives on a grid for DFT, caching in shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n (size of grid), x (input data array), y (output array)
// bounds: 0 <= i < n
// launch: n threads per block, 1 block

extern "C" __global__ void kernel_entry(int n, const float* x, float* y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float val = 0.0f;
    float deriv = 0.0f;

    // Example basis function and its derivative
    for (int j = 0; j < n; ++j) {
        float diff = idx - j;
        float distance = fmaxf(fabsf(diff), 1e-6f); // Avoid division by zero
        val += exp(-distance * distance);
        deriv -= 2.0f * diff * exp(-distance * distance);
    }

    y[n + idx] = deriv; // Store derivative in the second half of output array
    y[idx] = val; // Move this line to introduce WAR race
}
