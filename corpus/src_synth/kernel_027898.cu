// task: Parallel biquad filter implementation for `float` audio
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_signal: input audio signal (input)
// bounds: input_signal size must be a multiple of blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x must match input_signal size

__device__ float apply_biquad_filter(float x, float* b, float* z) {
    float y = b[0] * x + b[1] * z[0] + b[2] * z[1];
    z[1] = z[0];
    z[0] = x - (b[1] * y + b[2] * z[1]);
    return y;
}

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, float* b, float* z) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    // Inject out-of-bounds write
    output_signal[index] = apply_biquad_filter(input_signal[index], b, &z[index * 2]);
    output_signal[index + 1] = -1.0f; // Out-of-bounds write here
}
