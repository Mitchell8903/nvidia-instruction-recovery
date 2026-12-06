// task: Ant tour length computation using fmaxf for positive accumulation (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dists - float array of distances between cities
// bounds: grid size must be at least 1, block size must be a power of 2
// launch: gridDim.x * blockDim.x must be equal to the number of cities
extern "C" __global__ void kernel_entry(const float* dists, float* tour_len) {
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ float shared_dists[];
    shared_dists[tid] = (gid < gridDim.x * blockDim.x) ? dists[gid] : 0.0f; // Remove if condition

    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && gid + s < gridDim.x * blockDim.x) {
            shared_dists[tid] += fmaxf(0.0f, shared_dists[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        tour_len[blockIdx.x] = shared_dists[0];
    }
}
