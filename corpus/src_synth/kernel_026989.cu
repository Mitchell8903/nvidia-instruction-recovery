// task: Simulate video frame compression (intra-frame quantization) on `int8` YUV blocks.
// injection_type: safe

// args:   input: pointer to input int8 YUV block, output: pointer to output quantized int8 YUV block, min_val: minimum value for quantization, max_val: maximum value for quantization, num_threads: number of threads per block
// bounds: none (valid grid/block sizes are assumed)
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ int clamp(int val, int min_val, int max_val) {
    if (val < min_val) return min_val;
    if (val > max_val) return max_val;
    return val;
}

extern "C" __global__ void kernel_entry(const int8_t* input, int8_t* output, int min_val, int max_val, int num_threads) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_threads) return;

    int value = input[idx];
    int quantized_value = clamp(value - min_val, 0, max_val - min_val);
    output[idx] = quantized_value;
}
