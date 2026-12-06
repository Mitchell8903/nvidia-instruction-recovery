// task: Sort `int` array using a cooperative groups `thread_block` `sort` primitive (conceptual)
// injection_type: oob_write

#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__device__ void bitonicSort(int* d_data, int size) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x * blockDim.x + threadIdx.x;
    int half = size >> 1;

    while (half > 0) {
        __syncthreads();
        if (tid < half) {
            int a = d_data[bid];
            int b = d_data[bid + half];

            bool dir = (tid & half) == 0;
            if (dir ? (a > b) : (a < b)) {
                d_data[bid] = b; // OOB WRITE HERE
                d_data[bid + half] = a;
            }
        }
        half >>= 1;
    }
}

extern "C" __global__ void kernel_entry(int* d_data, int size) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x * blockDim.x + threadIdx.x;

    bitonicSort(d_data + bid, size);
}
