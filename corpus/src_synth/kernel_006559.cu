// task: SPH particle density calculation with a custom kernel function (float).
// injection_type: war_data_race

// args:   float* pos - positions of particles, float* rho - densities of particles, float h - smoothing length, int N - number of particles
// bounds: N > 0, pos and rho are valid arrays of size N
// launch: blockDim.x * gridDim.x >= N

#include <cuda_runtime.h>

__device__ float gaussian(float r, float h) {
    return (1.0f / (h * sqrt(3.141592653589793f))) * exp(-r * r / (2.0f * h * h));
}

extern "C" __global__ void kernel_entry(float* pos, float* rho, float h, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (long long i = 0; i < N; ++i) {
        float dx = pos[idx * 3] - pos[i * 3];
        float dy = pos[idx * 3 + 1] - pos[i * 3 + 1];
        float dz = pos[idx * 3 + 2] - pos[i * 3 + 2];
        float r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r <= h) {
            sum += gaussian(r, h);
        }
    }

    // Removed __syncthreads(); introducing WAR data race
    rho[idx] = sum; // Swap the order of read and write to introduce WAR race
}
