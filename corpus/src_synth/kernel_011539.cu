// task: Reduction for finding bottom N values and their indices in int array per block
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array, N: number of bottom values to find
// bounds: input size must be divisible by blockDim.x
// launch: gridDim.x * blockDim.x must be greater than or equal to the size of input

__device__ __forceinline__ void min_reduce(int* input, int* output, int* indices, int N) {
    extern __shared__ int s_data[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        s_data[tid] = input[i];
        indices[tid] = i;
    } else {
        s_data[tid] = INT_MAX;
        indices[tid] = -1;
    }
    __syncthreads();

    // Reduction within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_data[tid + s] < s_data[tid]) {
                s_data[tid] = s_data[tid + s];
                indices[tid] = indices[tid + s];
            }
        }
        __syncthreads();
    }

    // Write result for this block
    if (tid == 0) {
        output[blockIdx.x] = s_data[0];
        indices[blockIdx.x] = indices[0];
    }
}

extern "C" __global__ void kernel_entry(int* input, int* output, int* indices, int N) {
    min_reduce(input + blockIdx.x * blockDim.x, output + blockIdx.x, indices + blockIdx.x * blockDim.x, N);
}
