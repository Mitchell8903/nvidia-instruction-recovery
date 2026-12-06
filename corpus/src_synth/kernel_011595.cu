// task: Hierarchical max reduction (thread, warp, block, global atomic) for 1D int array
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int max_reduction(int a, int b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < size) {
        shared[tid] = input[idx];
    } else {
        shared[tid] = INT_MIN; // Initialize to smallest possible value
    }
    __syncthreads();

    // Perform local reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = max_reduction(shared[tid], shared[tid + s]);
        }
    }

    // Write result to output array
    if (tid == 0) {
        atomicMax(output, shared[0]);
    }
}
