// task: Reduction to find min absolute value in int array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input array of integers, n: number of elements in the array
// bounds: input is a valid pointer to at least n elements, n > 0
// launch: threads per block = 256, blocks per grid calculated based on n

__device__ int min_abs(int a, int b) {
    return abs(a) < abs(b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int* input, int* output, int n) {
    extern __shared__ int shared_mem[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        shared_mem[tid] = abs(input[i]);
    } else {
        shared_mem[tid] = INT_MAX;
    }
    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_mem[tid] = min_abs(shared_mem[tid], shared_mem[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = shared_mem[0];
    }
}
