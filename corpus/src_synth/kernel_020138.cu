// task: Initialize random velocities for Maxwell-Boltzmann distribution (float, Box-Muller)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *velocities - output array of velocities, char N - number of particles, char D - dimensionality
// bounds: N > 0, D = 3
// launch: grid-stride loop, full block occupancy

__device__ float box_muller(float u1, float u2) {
    const float pi = 3.14159265358979f;
    return sqrt(-2 * log(u1)) * cos(2 * pi * u2);
}

extern "C" __global__ void kernel_entry(float *velocities, char N, char D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float r1 = __ldg(&velocities[idx * D]);
    float r2 = __ldg(&velocities[idx * D + 1]);

    velocities[idx * D] = box_muller(r1, r2);
    velocities[idx * D + 1] = box_muller(r1, r2); // WAW data race here
    velocities[idx * D + 2] = box_muller(r1, r2);
}
