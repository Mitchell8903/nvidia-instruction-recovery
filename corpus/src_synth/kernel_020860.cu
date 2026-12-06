// task: Quantization-aware training fake quantization (round and clamp)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,  // Input data
    float* output,      // Output data
    int rows,           // Number of rows in the input/output matrix
    int cols            // Number of columns in the input/output matrix
) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(rows * cols)) return;

    float value = input[tid];
    float quantized_value = round(value);
    quantized_value = fmaxf(0.0f, fminf(1.0f, quantized_value));

    output[tid] = quantized_value;
}
