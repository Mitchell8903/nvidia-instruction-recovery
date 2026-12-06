// task: Re-index point cloud after filtering to remove gaps (float3, `__ballot_sync` for compaction, `__popc` for new indices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* input, float3* output, char* filter_mask, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_points)) return;

    if (filter_mask[idx] == 1) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        int new_idx = __popc(__ballot_sync(0xffffffffu, filter_mask[idx] != 0));
        output[new_idx] = input[idx];
    }
}
