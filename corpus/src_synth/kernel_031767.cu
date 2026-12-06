// task: State estimation bad data identification (normalized residuals, double threshold)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: float* - Pointer to input data array
//        residuals: float* - Pointer to residual data array
//        thresholds: float[2] - Double threshold values for bad data identification
// bounds: input_data and residuals are at least of size gridDim.x * blockDim.x
// launch: 1D block and grid sizes as needed

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(float* input_data, float* residuals, float thresholds[2]) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float residual = residuals[idx];
    if (residual < -thresholds[0] || residual > thresholds[1]) {
        input_data[idx] = 0.0f; // Mark bad data as zero
    } else {
        __syncthreads(); // Injected barrier divergence
        input_data[idx] = clamp(input_data[idx], -1.0f, 1.0f); // Clamp good data
    }
}
