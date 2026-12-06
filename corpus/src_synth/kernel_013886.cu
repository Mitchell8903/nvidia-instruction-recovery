// task: Float 1D Discrete Sine Transform (DST)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: float pointer to input array, n: size of the array, result: float pointer to output array
// bounds: n must be a power of 2 and greater than 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* input_data, int n, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Compute DST using the formula
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += input_data[k] * sin((2 * idx + 1) * k * M_PI / (2 * n));
    }
    
    if (idx % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    result[idx] = sum * sqrt(2.0f / n);
}
