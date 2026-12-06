// task: Perform a bitmask-based filter for points (float3, `__ballot_sync` for compacting valid points)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points: input points, n: number of points
// bounds: n > 0
// launch: grid-stride loop with dynamic shared memory

__device__ int mask_points(float3* points, char* valid_mask, int n) {
    extern __shared__ char shared_mask[];
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    // Load points into shared memory
    if (id < n) {
        shared_mask[tid] = (points[id].x != 0.0f) && (points[id].y != 0.0f) && (points[id].z != 0.0f);
    } else {
        shared_mask[tid] = 0;
    }
    __syncthreads();

    // Compact valid points
    int global_valid_count = 0;
    for (int i = tid; i <= n; i += blockDim.x) { // Change '<' to '<=' to introduce out-of-bounds write
        if (shared_mask[i % blockDim.x]) {
            points[global_valid_count++] = points[i];
        }
    }

    __syncthreads();

    return global_valid_count;
}

extern "C" __global__ void kernel_entry(float3* points, char* valid_mask, int n) {
    int global_valid_count = mask_points(points, valid_mask, n);

    // Store the count of valid points
    if (threadIdx.x == 0) {
        valid_mask[0] = global_valid_count;
    }
}
