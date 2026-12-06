// task: Scatter elements to a tensor using indices (non-atomic)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - input data tensor, indices - index tensor, output - output data tensor
// bounds: input and indices have the same shape; output is large enough to hold all elements from input
// launch: gridDim.x * blockDim.x >= number of elements in input

__device__ void scatter(int* __restrict__ input, int* __restrict__ indices, float* __restrict__ output, long long num_elements) {
    for (long long idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_elements; idx += gridDim.x * blockDim.x) {
        if (indices[idx] >= 0 && indices[idx] <= num_elements) { // Injected out-of-bounds write
            atomicAdd(&output[indices[idx]], input[idx]);
        }
    }
}

extern "C" __global__ void kernel_entry(int* __restrict__ input, int* __restrict__ indices, float* __restrict__ output, long long num_elements) {
    scatter(input, indices, output, num_elements);
}
