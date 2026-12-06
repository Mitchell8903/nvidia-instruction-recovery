// task: Perform a warp-level selection of points based on a predicate (float3, `__ballot_sync` and `__shfl_sync` for compaction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, bool* predicates, float* selected_points, int num_points) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsize = blockDim.x;

    __shared__ float shared_points[256];
    __shared__ bool shared_predicates[256];

    // Load points and predicates into shared memory
    if (tid < num_points) {
        shared_points[tid] = points[tid];
        shared_predicates[tid] = predicates[tid];
    }

    // Warp-level selection using ballot_sync
    int warp_mask = __ballot_sync(0xFFFFFFFF, shared_predicates[tid]);
    int selected_index = __shfl_sync(warp_mask, tid, 0);

    __syncthreads(); // Removed to introduce the race

    if (tid % bsize == 0) {
        int global_index = bid * bsize + tid;
        if (global_index < num_points && selected_index < num_points && shared_predicates[selected_index]) {
            selected_points[global_index] = shared_points[selected_index];
        }
    }
}
