// task: Reduction of 1D int array using `__reduce_sync(block_group, max, val)` directly
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr: input array, len: length of the array
// bounds: 0 <= i < len for all valid accesses to arr[i]
// launch: min blockDim.x == 128

__device__ int __reduce_sync(int block_group, int max, int val) {
    if (block_group > 1) {
        int next_block = block_group / 2;
        max = __reduce_sync(next_block, max, __shfl_down_sync(0xFFFFFFFF, max, 1));
        block_group = next_block;
    }
    return max;
}

extern "C" __global__ void kernel_entry(int *arr, int len) {
    if (blockIdx.x * blockDim.x + threadIdx.x < len) {
        int val = arr[blockIdx.x * blockDim.x + threadIdx.x]; // Out-of-bounds read
        int max_val = __reduce_sync(blockDim.x / 128, 0, val);
        if (threadIdx.x == 0) {
            arr[blockIdx.x] = max_val;
        }
    }
}
