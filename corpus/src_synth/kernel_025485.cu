// task: Apply quantized Sigmoid activation (int8, lookup table)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input tensor of int8 values, output: output tensor for quantized sigmoid results, size: number of elements in the tensor
// bounds: input and output arrays are at least 'size' long
// launch: grid-stride loop, each thread processes one element

__device__ __forceinline__ float int8_to_float(int8_t x) {
    return static_cast<float>(x - 127.5f);
}

__device__ __forceinline__ int8_t float_to_int8(float x) {
    return static_cast<int8_t>(x * 127.5f + 127.5f);
}

extern "C" __global__ void kernel_entry(const int8_t* input, int8_t* output, size_t size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float x = int8_to_float(input[idx]);
    float sigmoid_x = 1.0f / (1.0f + exp(-x));
    output[idx] = sigmoid_x; // WAW data race introduced here
}
