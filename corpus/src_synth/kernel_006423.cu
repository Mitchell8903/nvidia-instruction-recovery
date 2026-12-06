// task: Compute the density of particles within a given radius (float, sum using shared memory cache)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: pointer to an array of particle positions and radii
// bounds: particles is at least [gridDim.x * blockDim.x] elements long
// launch: gridDim.x = number of particles, blockDim.x = 256

extern "C" __global__ void kernel_entry(float* particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    float radius = particles[idx];
    float density = 0.0f;
    extern __shared__ float shared_cache[];

    // Load data into shared memory
    int tid = threadIdx.x;
    int cache_idx = tid * 2;
    if (cache_idx < blockDim.x * 2) {
        shared_cache[cache_idx] = particles[idx];
        shared_cache[cache_idx + 1] = radius;
    }
    __syncthreads();

    // Compute density using grid-stride loop
    for (int i = idx; i <= gridDim.x; i += blockDim.x * gridDim.x) { // Out-of-bounds write here
        float dx = shared_cache[2 * i] - shared_cache[cache_idx];
        float dy = shared_cache[2 * i + 1] - shared_cache[cache_idx + 1];
        float distance = sqrtf(dx * dx + dy * dy);
        if (distance <= radius) {
            density += 1.0f;
        }
    }

    __syncthreads();

    // Sum up densities from all threads in block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            shared_cache[tid] += shared_cache[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        particles[idx] = shared_cache[0];
    }
}
