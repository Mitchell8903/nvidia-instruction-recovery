// task: Dequantize int16 embedding to float symmetric per-tensor
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* __restrict__ input, float* __restrict__ output, const char scale_factor, const short bias) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    const short quantized_value = static_cast<short>(input[index]);
    // Removed __syncthreads()
    const float dequantized_value = static_cast<float>(quantized_value * scale_factor) - bias;
    output[index] = dequantized_value; // Race condition here
}
