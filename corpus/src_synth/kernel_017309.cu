// task: Determine if a fragment is "orphaned" (no active connections) (int fragment_id, connectivity_flags)
// injection_type: raw_data_race

// args:   fragment_id: int - unique identifier for each fragment
//        connectivity_flags: const int* - array indicating connection status of each fragment
// bounds: 0 <= fragment_id < num_fragments
// launch: One block per fragment; grid size = num_fragments

#include <cuda_runtime.h>

__device__ bool is_fragment_orphaned(int fragment_id, const int* connectivity_flags) {
    return !(connectivity_flags[fragment_id] & (1 << 0)); // Assuming bit 0 indicates active connection
}

extern "C" __global__ void kernel_entry(int num_fragments, int fragment_id, const int* connectivity_flags, int* result) {
    if (fragment_id >= num_fragments) return; // Bounds check

    bool is_orphaned = is_fragment_orphaned(fragment_id, connectivity_flags);

    __shared__ int shared_result[32];
    shared_result[threadIdx.x] = is_orphaned ? 1 : 0;

    // Removed __syncthreads() to introduce RAW race
    if (threadIdx.x == 0) {
        result[blockIdx.x] = __popcll(__ballot_sync(0xFFFFFFFFFFFFFFFF, shared_result[0]));
    }
}
