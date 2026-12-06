// task: Generate Gaussian kernel weights 1D (float32, per-thread computation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sigma: standard deviation of the Gaussian kernel
// bounds: 0 <= x < gridDim.x
// launch: 1 block, gridDim.x threads

extern "C" __global__ void kernel_entry(float *output, float sigma) {
    long long idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    // Calculate the Gaussian kernel weight
    float x = static_cast<float>(idx);
    float exponent = -0.5f * x * x / (sigma * sigma);
    output[idx] = expf(exponent);

    // Removed __syncthreads()
}
