// task: Store nearest site ID and distance using `__shfl_down_sync` for warp-level min reduction (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* ids, float* distances, int n) {
    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x;
    const unsigned bdimx = blockDim.x;

    __shared__ float shared_distances[32];
    __shared__ int shared_ids[32];

    // Load data into shared memory
    if (tid < n) {
        shared_distances[tid] = distances[bid * blockDim.x + tid];
        shared_ids[tid] = ids[bid * blockDim.x + tid];
    }
    // Removed the syncthreads() here

    // Warp-level min reduction
    for (unsigned s = bdimx / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int other_id;
            float other_dist = __shfl_down_sync(0xFFFFFFFF, shared_distances[tid], s);
            if (other_dist < shared_distances[tid]) {
                shared_distances[tid] = other_dist;
                other_id = __shfl_down_sync(0xFFFFFFFF, shared_ids[tid], s);
                shared_ids[tid] = other_id;
            } else if (other_dist == shared_distances[tid]) {
                int other_id = __shfl_down_sync(0xFFFFFFFF, shared_ids[tid], s);
                if (shared_ids[tid] > other_id) {
                    shared_ids[tid] = other_id;
                }
            }
        }
    }

    // Write result back to global memory
    if (tid == 0) {
        distances[bid] = shared_distances[0];
        ids[bid] = shared_ids[0];
    }
}
