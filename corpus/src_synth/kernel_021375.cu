// task: Initialize double firefly positions and light intensities
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define NUM_FIREFLIES 1024

extern "C" __global__ void kernel_entry(double *positions, double *intensities) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NUM_FIREFLIES) return;

    // Initialize positions and intensities
    positions[idx] = static_cast<double>(idx); // Remove __syncthreads() here
    __syncthreads(); // Move it before the read phase
    intensities[idx] = 1.0 / (idx + 1.0);
}
