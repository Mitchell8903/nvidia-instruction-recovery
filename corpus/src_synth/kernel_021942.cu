// task: Perform a block-level sum of squared errors for fitness evaluation (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   f_input: input data array, size = N
// bounds: N is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be <= N

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const float* f_input, float* f_output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float input_value = f_input[idx];

    // Initialize shared memory
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = square(input_value);
    __syncthreads();

    // Block-level reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write result to global memory
    f_output[blockIdx.x] = s_data[0];  // Removed the if (threadIdx.x == 0) guard
}
