// task: LSD Radix sort small arrays of integers per warp using __shfl_sync
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr: input array to sort, n: number of elements in arr
// bounds: 0 <= n <= 512, arr points to a valid memory region accessible by the kernel
// launch: gridDim.x * blockDim.x >= n, blockDim.x == warp size (32)

__device__ __forceinline__ int warp_radix_sort(int key) {
    for (int i = 8; i > 0; i >>= 1) {
        int mask = ((1 << i) - 1) << (32 - i);
        int masked_key = key & mask;
        int other_key = __shfl_sync(0xFFFFFFFF, key ^ masked_key, (i == 4) ? 8 : 16);
        key = masked_key | (other_key ^ (key ^ masked_key));
    }
    return key;
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Sort each 32-element segment using warp shuffle
    arr[tid] = warp_radix_sort(arr[tid]);

    __syncthreads();

    // Reduce to smallest value in the segment
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && tid + stride < n) {
            arr[tid] = min(arr[tid], arr[tid + stride]);
        }
        __syncthreads();
    }

    // Write the smallest value in the segment to a shared memory buffer
    extern __shared__ int shared_buf[];
    if (tid < blockDim.x / 2 && tid + blockDim.x / 2 < n) {
        shared_buf[tid] = arr[tid];
    }
    __syncthreads();

    // Sort the shared memory buffer using warp shuffle
    for (int i = 8; i > 0; i >>= 1) {
        int mask = ((1 << i) - 1) << (32 - i);
        int masked_key = shared_buf[tid] & mask;
        int other_key = __shfl_sync(0xFFFFFFFF, shared_buf[tid] ^ masked_key, (i == 4) ? 8 : 16);
        shared_buf[tid] = masked_key | (other_key ^ (shared_buf[tid] ^ masked_key));
    }

    // Write the smallest value in the shared memory buffer back to global memory
    if (tid < blockDim.x / 2 && tid + blockDim.x / 2 < n) {
        arr[tid + blockDim.x / 2] = shared_buf[tid];
    }
}
