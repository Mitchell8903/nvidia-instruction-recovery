// task: Perform warp-level reduction to find minimum distance to obstacle (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   distances - input array of distances to obstacles (float)
// bounds: distances is a valid pointer to an array of n floats, where n >= 1
// launch: block size must be power of two

__device__ float reduce_min(float x, float y) {
    return min(x, y);
}

extern "C" __global__ void kernel_entry(const float* distances, float* result) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory
    if (i < blockDim.x) {
        sdata[tid] = distances[i];
    } else {
        sdata[tid] = INFINITY;  // Initialize with a large value
    }
    __syncwarp();  // Move the synchronization barrier here

    // Warp-level reduction
    for (int s = blockDim.x / 2; s > warpSize; s >>= 1) {
        if (tid < s) {
            sdata[tid] = reduce_min(sdata[tid], sdata[tid + s]);
        }
        __syncwarp();
    }

    // Block-level reduction
    if (tid == 0) {
        float block_min = sdata[0];
        for (int offset = warpSize; offset < blockDim.x / 2; offset <<= 1) {
            if (blockIdx.x * blockDim.x + tid >= offset) {
                block_min = reduce_min(block_min, sdata[tid - offset]);
            }
        }
        result[blockIdx.x] = block_min;
    }
}
