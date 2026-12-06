// task: Generate integral prefactors and normalization constants for Gaussian basis functions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input values (float)
// bounds: x is in [-5, 5]
// launch: grid-stride loop, block size should be a power of two
extern "C" __global__ void kernel_entry(float* prefactors, float* normalization_constants, const float* x) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Compute Gaussian prefactor and normalization constant
    float value = x[idx];
    normalization_constants[idx] = 1.0f / sqrt(2.0f * M_PI) * exp(-0.5f * value * value);
    prefactors[idx] = exp(-value * value);

    __syncthreads();
}
