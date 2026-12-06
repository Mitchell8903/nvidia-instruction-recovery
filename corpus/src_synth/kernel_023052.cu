// task: Generate random numbers (float) `r1`, `r2` for all particles for velocity update.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r1: output float array to store random number 1
//         r2: output float array to store random number 2
// bounds: r1 and r2 must have enough space for all particles
// launch: grid-stride loop, each thread computes one pair of random numbers

extern "C" __global__ void kernel_entry(float* r1, float* r2) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long num_particles = static_cast<long long>(gridDim.x) * blockDim.x;

    if (tid < num_particles) {
        // Generate random numbers using XORShift
        unsigned int seed = static_cast<unsigned int>(tid);
        seed ^= seed << 13;
        seed ^= seed >> 7;
        r1[tid] = static_cast<float>(seed) * (1.0f / UINT_MAX); // Removed __syncthreads()

        seed ^= seed << 6;
        seed ^= seed >> 16;
        seed ^= seed << 10;
        r2[tid] = static_cast<float>(seed) * (1.0f / UINT_MAX);
    }
}
