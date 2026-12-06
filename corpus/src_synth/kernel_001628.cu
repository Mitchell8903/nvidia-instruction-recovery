// task: Dequantize int8 tensor to half precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, short* output, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_elements)) return;

    char in_value = input[idx];
    // Removed __syncthreads() here
    short out_value = static_cast<short>(static_cast<int>(in_value) * 16.0f); // Scale to half precision
    output[idx] = out_value;
}
