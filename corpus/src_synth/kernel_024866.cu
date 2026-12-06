// task: Compute element-wise reciprocal of a double vector.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - pointer to the input array, output - pointer to the output array, size - number of elements in the arrays
// bounds: input and output must be valid pointers, size must be a positive integer
// launch: gridDim.x * blockDim.x >= size

__device__ double reciprocal(double x) {
    return 1.0 / x;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size && threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads();
    }

    if (idx < size) {
        output[idx] = reciprocal(input[idx]);
    }
}
