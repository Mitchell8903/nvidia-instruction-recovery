// task: Generate random initial velocities for atoms from a Maxwell-Boltzmann distribution, float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N - number of atoms, seed - random seed
// bounds: N > 0, seed >= 0
// launch: N <= gridDim.x * blockDim.x

__device__ float randf(unsigned int* seed) {
    unsigned int old = *seed;
    *seed = old * 1664525 + 1013904223u;
    return (old >> 9) / 1.0f / (1 << 23);
}

__device__ float maxwell_boltzmann(float T, float m) {
    float a = sqrt(8 * M_PI * T / m);
    return a * exp(-a * a / 2);
}

extern "C" __global__ void kernel_entry(int N, float T, float m, float* velocities, unsigned int* seed) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float r1 = randf(seed);
    float r2 = randf(seed);

    float theta = 2 * M_PI * r1;
    float u = 2 * sqrt(T / m) * r2;

    velocities[idx] = u * cos(theta); // WAW race introduced here
}
