// task: Apply stream compaction to remove inactive cells (int, cooperative groups, segmented scan)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: input array of integers
// bounds: gridDim.x * blockDim.x * 2 <= size of input_data
// launch: gridDim.x * blockDim.x should be a multiple of warpSize

__device__ __forceinline__ int active_count(int* data, int tid) {
    if (tid < warpSize) {
        return __popc(__ballot_sync(0xFFFFFFFF, data[tid] != 0));
    }
    return 0;
}

extern "C" __global__ void kernel_entry(int* input_data, int* output_data, int* active_mask, int size) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) {
        active_mask[tid] = (input_data[gid] != 0);
    }

    // Removed __syncthreads() here to create a RAW race
    // __syncthreads();

    if (tid == 0) {
        int count = 0;
        for (int i = 0; i < warpSize; ++i) {
            count += __popc(active_mask[i]);
        }
        active_mask[0] = count;
    }

    __syncthreads();

    const int warp_id = tid / warpSize;
    const int lane_id = tid % warpSize;

    if (gid >= size) return;

    int offset = 0;
    for (int i = 1; i <= warp_id; ++i) {
        offset += active_mask[i - 1];
    }

    if (lane_id == 0) {
        output_data[offset + lane_id] = input_data[gid];
    }
}
