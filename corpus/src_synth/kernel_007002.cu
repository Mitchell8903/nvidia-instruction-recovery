// task: Calculate average velocity per block using `__shfl_sync` (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   velocities: input array of velocities, float*
// bounds: grid size must be at least 1; block size must be a power of 2 and <= warp size
// launch: one block per group of warp_size elements in the input

__device__ float average_velocity(float* velocities) {
    int idx = threadIdx.x;
    __shared__ float shared[32];
    if (idx < blockDim.x) {
        shared[idx] = velocities[idx];
    }
    // Divergent barrier
    if (idx % 2 == 0) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared[idx] += shared[idx + s];
        }
        __syncthreads();
    }

    return idx == 0 ? shared[0] / blockDim.x : 0;
}

extern "C" __global__ void kernel_entry(float* velocities, float* results) {
    int blockId = blockIdx.x;
    int blockStart = blockId * blockDim.x;
    if (blockStart >= gridDim.x * blockDim.x) return;

    float avg = average_velocity(velocities + blockStart);
    if (threadIdx.x == 0) {
        results[blockId] = avg;
    }
}
