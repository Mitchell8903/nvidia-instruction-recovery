// task: Fused Transform-Quantize for 32x32 block (int16, `__longlong_as_double` for wide ops)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data, output: output data, scale_factor: quantization factor, bias: quantization bias
// bounds: input is 2D with dimensions multiples of 32x32, output has the same dimensions
// launch: grid stride loop with block size 32x32

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, double scale_factor, double bias) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long i = tid / 32;
    const long long j = tid % 32;

    if (i >= gridDim.y || j >= gridDim.x) return;

    int16_t value = input[i * gridDim.x + j];
    double scaled_value = __longlong_as_double(value) * scale_factor + bias;
    int16_t quantized_value = static_cast<int16_t>(scaled_value);

    output[i * gridDim.x + j] = quantized_value;
}
