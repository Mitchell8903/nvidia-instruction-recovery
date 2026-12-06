// task: Compute mean of a float vector
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sum_array(float* data, int size) {
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        local_sum += data[i];
    }
    return local_sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    float partial_sum = sum_array(input + blockIdx.x * blockDim.x, blockDim.x);
    __syncthreads();

    // Remove the if (threadIdx.x == 0) guard to allow multiple threads to write to the same address
    output[blockIdx.x] = partial_sum;  // Introducing WAW data race here
}
