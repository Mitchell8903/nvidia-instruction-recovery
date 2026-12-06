// task: Deconvolute mixed charge state precursors in MS1 data (float, correlation, multi-component)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    int input_size,
    float* output,
    float threshold,
    float decay_rate)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= input_size) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i <= input_size; ++i) { // Injected out-of-bounds read
        sum += input[i] * exp(-(idx - i) / decay_rate);
    }

    output[idx] = (sum > threshold) ? sum : 0.0f;
}
