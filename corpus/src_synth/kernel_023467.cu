// task: Monte Carlo Integration for float 3D sphere volume (f(x,y,z)=1 inside sphere) with per-block partial sums to global memory using Halton sequences
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   radius: radius of the sphere, n_samples: total number of samples per block, seed: seed for Halton sequence
// bounds: radius > 0, n_samples > 0, seed >= 0
// launch: grid size * block size should be large enough to cover the desired sample space

extern "C" __global__ void kernel_entry(float radius, int n_samples, unsigned long long* seeds) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x, y, z;
    float sum = 0.0f;

    // Generate Halton sequence points
    for (int i = 0; i < n_samples; ++i) {
        unsigned long long s = seeds[idx] + i;
        x = (s % 2ULL) * 1.0f - 1.0f;
        s /= 2ULL;
        y = (s % 3ULL) * 1.0f - 1.0f;
        s /= 3ULL;
        z = (s % 5ULL) * 1.0f - 1.0f;

        // Scale to the sphere
        float norm = x * x + y * y + z * z;
        if (norm <= radius * radius) {
            sum += 1.0f;
        }
    }

    __shared__ float block_sum[32];
    int tid = threadIdx.x;
    block_sum[tid] = sum;
    __syncthreads();

    // Tree-reduction to compute block sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            block_sum[tid] += block_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        // WAW data race vulnerability: replace atomicAdd with a plain write
        seeds[idx % blockDim.x] = block_sum[0];
    }
}
