// task: Compute `float` plasma frequency from electron density.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* densities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float density = densities[idx];
    // Removed __syncthreads()
    float plasma_frequency = sqrt(4.0f * M_PI * density);
    output[idx] = plasma_frequency;
}
