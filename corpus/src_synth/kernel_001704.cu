// task: Element-wise bitwise NOT for int32
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int32_t bitwise_not(int32_t value) {
    return ~value;
}

extern "C" __global__ void kernel_entry(int32_t* output, const int32_t* input, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        // Removed the syncthreads() to introduce a race
        output[index] = bitwise_not(input[index]);
    }
}
