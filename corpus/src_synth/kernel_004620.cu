// task: Find median of an array of integers (selection algorithm variant)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int n) {
    if (n <= 0) return;

    // Shared memory for loading data into the block
    extern __shared__ int shared_data[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < n) {
        shared_data[tid] = input[idx];
    } else {
        shared_data[tid] = 0; // Initialize out-of-bounds elements to zero
    }
    __syncthreads();

    int stride = blockDim.x / 2;
    while (stride > 0) {
        if (tid < stride) {
            shared_data[tid] = (shared_data[tid] < shared_data[tid + stride]) ? shared_data[tid] : shared_data[tid + stride];
        }
        __syncthreads();
        stride >>= 1;
    }

    // Write the result back to global memory
    if (tid == 0) {
        input[blockIdx.x] = shared_data[0];
    }
}
