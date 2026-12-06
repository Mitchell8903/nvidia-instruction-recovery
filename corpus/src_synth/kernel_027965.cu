// task: Extract formants from `float` LPC coefficients
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_FORMANTS 16
#define LPC_COEFFS_PER_FRAME 25

__device__ float computeFormant(float* lpc, int order, float freq) {
    float formant = 0.0f;
    for (int k = 1; k <= order / 2; ++k) {
        if (order % k == 0) {
            float term = exp(-freq * cos(2 * M_PI * k / order)) * lpc[k];
            formant += term;
        }
    }
    return formant;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int numFrames, int frameSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numFrames) {
        for (int i = 0; i < MAX_FORMANTS; ++i) {
            int offset = idx * frameSize;
            float formant = computeFormant(&input[offset], LPC_COEFFS_PER_FRAME, i * 100.0f);
            output[offset + i] = formant; // WAW race here
        }
    }
}
