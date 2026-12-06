// task: Interpolate missing trace samples using linear interpolation, single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_input: input data (float), n_samples: number of samples (int), d_output: output data (float)
// bounds: 0 <= i < n_samples
__device__ float interpolate(float a, float b, float t) {
    return a + t * (b - a);
}

extern "C" __global__ void kernel_entry(const float* d_input, int n_samples, float* d_output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_samples) {
        if (idx == 0) {
            d_output[idx] = d_input[idx];
        } else if (idx == n_samples - 1) {
            d_output[idx] = d_input[idx];
        } else {
            float t = idx; // Linear interpolation factor
            d_output[idx] = interpolate(d_input[idx - 1], d_input[idx + 1], t);
        }
    }
}
