// task: HLG OETF (Hybrid Log-Gamma Opto-Electrical Transfer Function, float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // HLG OETF formula
    const float gamma = 2.40; // gamma constant for OETF
    const float a = 1.5586f;
    const float b = 0.9362f;
    const float c = 4.7795f;

    if (input[idx] <= 0.0f) {
        output[idx] = 0.0f;
    } else if (input[idx] <= 1.0f) {
        output[idx] = a * input[idx] * input[idx];
    } else if (input[idx] <= c) {
        output[idx] = b * log(input[idx]) + 1.0f;
    } else {
        output[idx] = gamma * input[idx] - (gamma - 1.0f);
    }

    // Inject OOB read vulnerability
    float oob_value = input[idx + 1]; // Shifted read index by +1
}
