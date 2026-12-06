// task: Gather elements from a tensor using indices (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - float pointer to input tensor, indices - int pointer to index tensor, output_data - float pointer to output tensor, N - size of the input tensor
// bounds: N > 0, indices[i] is a valid index for input_data
// launch: blockIdx.x * blockDim.x + threadIdx.x must be less than or equal to N

__device__ void gather_elements(float* __restrict__ input_data, int* __restrict__ indices, float* __restrict__ output_data, int N) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx <= N) { // oob write vulnerability
        output_data[threadIdx.x] = input_data[indices[global_idx]];
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ input_data, int* __restrict__ indices, float* __restrict__ output_data, int N) {
    gather_elements(input_data, indices, output_data, N);
}
