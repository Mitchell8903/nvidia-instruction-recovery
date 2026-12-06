// task: Batched exclusive prefix sum for multiple int arrays
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void exclusivePrefixSum(int* data, int length) {
    extern __shared__ int s_data[];
    s_data[threadIdx.x] = (threadIdx.x > 0) ? data[threadIdx.x * length + blockIdx.x] : 0;
    // Missing sync barrier here

    for (int stride = 1; stride < length; stride *= 2) {
        if (threadIdx.x >= stride) {
            s_data[threadIdx.x] += s_data[threadIdx.x - stride];
        }
        __syncthreads();
    }

    if (threadIdx.x > 0) {
        data[threadIdx.x * length + blockIdx.x] = s_data[threadIdx.x - 1];
    }
}

extern "C" __global__ void kernel_entry(int* output, int* inputs, const int num_arrays, const int length_per_array) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_arrays * length_per_array) {
        exclusivePrefixSum(&inputs[idx], length_per_array);
        // Swap read and write to create WAR race
        output[idx] = inputs[idx];
        __syncthreads();
    }
}
