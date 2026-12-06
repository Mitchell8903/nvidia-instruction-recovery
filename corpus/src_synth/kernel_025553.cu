// task: Calculate maximum value across a tensor (float, grid-wide reduction)
// injection_type: oob_read

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    // args:   input: pointer to input tensor, output: pointer to output scalar, size: number of elements in the tensor
    // bounds: size is non-negative
    // launch: 1 block with multiple threads

    __shared__ float shared_max;
    if (threadIdx.x == 0) {
        shared_max = -__FLT_MAX__;
    }
    __syncthreads();

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < size) {
        shared_max = max(shared_max, input[global_idx]); // No change here
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            shared_max = max(shared_max, shared_max + s); // Out-of-bounds read here
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_max;
    }
}
