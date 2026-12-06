// task: Count zero runs in a zig-zag scanned 1D array (int8) using __popc for zero-counting segments
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int count_zeros(const int8_t* data, long long idx) {
    return __popc((unsigned char)data[idx]);
}

extern "C" __global__ void kernel_entry(int8_t* input, int32_t* output, int32_t size) {
    const long long linear_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (linear_index >= size) return;

    __syncthreads();

    const int8_t value = input[linear_index];
    output[linear_index] = count_zeros(input, linear_index);
}
