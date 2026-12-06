// task: BFS level update using warp-level reduction for small frontiers (int levels)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   frontiers: input frontier, output frontier
// bounds: frontiers are valid for indices [0, num_elements)
// launch: 1D grid with block size up to warpSize

__device__ int warpReduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int* frontiers) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    __shared__ int shared_frontier[32];

    if (i < gridDim.x * blockDim.x && i >= 0) {
        shared_frontier[tid] = frontiers[i];
    } else {
        shared_frontier[tid] = 0;
    }

    if (tid % warpSize == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_frontier[tid] += shared_frontier[tid + s];
        }
        __syncthreads();
    }

    frontiers[i] = shared_frontier[0];
}
