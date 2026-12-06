// task: Apply Kaiser window (beta=10) to float audio frame
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input audio data, output: pointer to output audio data, len: length of the audio frame
// bounds: len > 0
// launch: grid-stride loop with 1 block and len threads

__device__ float kaiser_window(long long i, long long len) {
    if (i < 0 || i >= len) return 0.0f;
    double x = static_cast<double>(i) / (len - 1);
    double beta = 10.0;
    double I0 = 1.0; // Bessel function of the first kind at zero
    double kaiser_numerator = I0 * exp(-beta * beta * (1.0 - x * x));
    double kaiser_denominator = I0 * exp(-beta * beta);
    return static_cast<float>(kaiser_numerator / kaiser_denominator);
}

extern "C" __global__ void kernel_entry(float* input, float* output, long long len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    output[idx] = input[idx] * kaiser_window(idx, len);
}
