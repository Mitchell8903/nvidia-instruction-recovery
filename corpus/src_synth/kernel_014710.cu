// task: Generate normal float numbers (Box-Muller) with a fixed seed per block and different seeds per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: seed for random number generation, mu: mean of normal distribution, sigma: standard deviation
// bounds: none
// launch: grid-stride loop with blockIdx.x, threadIdx.x as indices
extern "C" __global__ void kernel_entry(int* seed, float* mu, float* sigma, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int s = seed[idx];
    
    // Box-Muller transform
    float u1 = (s >> 16) / 65535.0f;
    float u2 = (s & 65535) / 65535.0f;
    float z0 = sqrt(-2.0f * log(u1)) * cos(2.0f * M_PI * u2);
    
    // Apply mean and standard deviation
    output[idx] = mu[idx] + sigma[idx] * z0;

    // Update seed for next time
    s *= 1664525;
    s += 1013904223;
    seed[idx] = s; // Remove __syncthreads() here to introduce WAR race
}
