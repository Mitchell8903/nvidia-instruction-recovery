// task: Calculate F1 score components using warp-level reduction (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   true_positives: int* - Array of true positive counts per block
// bounds: true_positives must be allocated with size equal to gridDim.x
// launch: 1D launch, gridDim.x blocks, each block processes one element

__device__ __forceinline__ int warpReduceSum(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int* true_positives) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize shared memory (if needed)
    extern __shared__ int shared_data[];

    if (tid < gridDim.x) {
        int tp = true_positives[bid];
        int result = warpReduceSum(tp);
        if (tid == 0) {
            shared_data[bid] = result;
        }
    }

    __syncthreads();

    if (tid < blockDim.x && tid >= gridDim.x % blockDim.x) {
        int block_sum = 0;
        for (int i = tid; i < gridDim.x; i += blockDim.x) {
            block_sum += shared_data[i];
        }
        true_positives[bid] = block_sum;
    }
}
