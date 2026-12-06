// task: Batched deduplication of int arrays, with cooperative groups per batch.
// injection_type: safe

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#define BATCH_SIZE 1024
#define GROUP_SIZE 32

__device__ bool is_unique(int* arr, int idx) {
    // cooperative group for this block
    cooperative_groups::thread_block g = cooperative_groups::this_thread_block();
    
    // shared memory to store unique elements
    __shared__ int shared_arr[BATCH_SIZE];
    
    // load data into shared memory
    if (idx < BATCH_SIZE) {
        shared_arr[idx] = arr[idx];
    }
    __syncthreads();
    
    // check for uniqueness within group
    bool unique = true;
    int tid = g.thread_rank();
    for (int i = 0; i < GROUP_SIZE; ++i) {
        if (tid != i && shared_arr[tid] == shared_arr[i]) {
            unique = false;
            break;
        }
    }
    __syncthreads();
    
    return unique;
}

extern "C" __global__ void kernel_entry(int* arr, char* mask, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        if (is_unique(arr, idx)) {
            mask[idx] = 1;
        } else {
            mask[idx] = 0;
        }
    }
}
