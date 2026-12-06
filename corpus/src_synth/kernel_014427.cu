// task: Compute reconstruction error for 1D IDWT (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: input float array of length N
// bounds: N must be a power of 2, N > 0
// launch: gridDim.x * blockDim.x should be at least N / 2

__device__ float calculate_error(float* data, int index) {
    int n = blockDim.x * gridDim.x;
    __shared__ float s_data[128];
    s_data[threadIdx.x] = data[index];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_data[threadIdx.x] -= s_data[threadIdx.x + stride];
        }
        __syncthreads();
    }
    return s_data[0];
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_error, int N) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N / 2) {
        output_error[index] = calculate_error(input_data, index);
    }
}
