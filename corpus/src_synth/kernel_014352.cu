// task: Soft thresholding of 1D wavelet coefficients (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input/output array of float wavelet coefficients
// bounds: len must be a multiple of blockDim.x * gridDim.x, data is at least len elements long
// launch: one block per coefficient, len / blockDim.x blocks

__device__ float soft_threshold(float coeff, float threshold) {
    if (coeff > 0.0f)
        return coeff - threshold;
    else if (coeff < 0.0f)
        return coeff + threshold;
    else
        return 0.0f;
}

extern "C" __global__ void kernel_entry(float* data, float threshold, int len) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= len) return;

    // WAR Vulnerability Injection: Remove the sync thread
    float coeff = data[index];  // read phase
    data[index] = soft_threshold(coeff, threshold);  // write phase
}
