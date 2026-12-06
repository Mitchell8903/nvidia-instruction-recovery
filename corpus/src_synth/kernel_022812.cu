// task: Initialize particle velocities (float) to zero using warp-fill.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vel: pointer to particle velocities (float)
// bounds: vel is a 1D array of size N
// launch: grid-stride loop with block size multiple of warp size

extern "C" __global__ void kernel_entry(float* vel, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float temp = vel[idx];
        vel[idx] = 0.0f;  // Missing __syncthreads() here
        vel[idx] += temp; // Incorrect order of read and write
    }
}
