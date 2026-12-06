// task: Sort `int` array where elements are small (0-31) using parallel Counting Sort
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input (input array), output (output array), n (number of elements)
// bounds: n > 0, input[i] in [0, 31]
// launch: grid-stride loop, block size should be at least 32 for good occupancy
extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    __shared__ int count[32];
    __shared__ int prefix_sum[32];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (tid < 32) {
        count[tid] = 0;
        prefix_sum[tid] = 0;
    }
    __syncthreads();

    if (gid < n) {
        atomicAdd(&count[input[gid]], 1);
    }
    __syncthreads();

    // Compute prefix sum
    for (int i = 1; i < 32; ++i) {
        count[i] += count[i - 1];
    }
    __syncthreads();

    if (gid < n) {
        int index = input[gid];
        output[count[index]] = input[gid]; // Out-of-bounds read
        atomicAdd(&count[index], -1);
    }
}
