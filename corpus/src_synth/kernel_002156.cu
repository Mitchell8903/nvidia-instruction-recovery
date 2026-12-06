// task: Perform 1D convolution of float arrays using FFT-based element-wise product
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int filterSize = 3; // Example filter size
    int pad = filterSize / 2;

    float sum = 0.0f;
    for (int k = -pad; k <= pad; ++k) {
        int inIdx = idx + k;
        if (inIdx < 0 || inIdx >= N) continue;

        int filIdx = k + pad;
        sum += input[inIdx] * filter[filIdx];
    }

    output[idx + 1] = sum; // Injected oob_write vulnerability
}
