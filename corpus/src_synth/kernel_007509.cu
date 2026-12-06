// task: Compute particle density using shared memory for neighbor particle data (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *density - output array for density values
// bounds: gridDim.x and blockDim.x are positive integers
// launch: 1D launch with grid size equal to number of particles
extern "C" __global__ void kernel_entry(float *density) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_density = 0.0f;

    if (idx < blockDim.x * gridDim.x) {
        // Compute density for the current particle
        for (int offset = -1; offset <= 1; ++offset) {
            long long neighbor_idx = idx + offset * blockDim.x;
            if (neighbor_idx >= 0 && neighbor_idx < blockDim.x * gridDim.x) {
                local_density += __ldg(density + neighbor_idx);
            }
        }
    }

    // Store the result in shared memory
    extern __shared__ float s_density[];
    s_density[threadIdx.x] = local_density;
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Reduce to get the final density for the current particle
    if (blockDim.x >= 512) { s_density[threadIdx.x] += s_density[threadIdx.x + 512]; }
    if (blockDim.x >= 256) { s_density[threadIdx.x] += s_density[threadIdx.x + 256]; }
    if (blockDim.x >= 128) { s_density[threadIdx.x] += s_density[threadIdx.x + 128]; }
    if (blockDim.x >= 64) { s_density[threadIdx.x] += s_density[threadIdx.x + 64]; }
    if (blockDim.x >= 32) { s_density[threadIdx.x] += s_density[threadIdx.x + 32]; }
    if (blockDim.x >= 16) { s_density[threadIdx.x] += s_density[threadIdx.x + 16]; }
    if (blockDim.x >= 8) { s_density[threadIdx.x] += s_density[threadIdx.x + 8]; }
    if (blockDim.x >= 4) { s_density[threadIdx.x] += s_density[threadIdx.x + 4]; }
    if (blockDim.x >= 2) { s_density[threadIdx.x] += s_density[threadIdx.x + 2]; }
    if (blockDim.x >= 1) { s_density[threadIdx.x] += s_density[threadIdx.x + 1]; }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        density[idx] = s_density[0];
    }
}
