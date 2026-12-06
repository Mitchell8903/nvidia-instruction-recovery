// task: Cross-correlation for source localization (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *source, float *kernel, int sourceSize, int kernelSize, float *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sourceSize || idx < kernelSize) return;

    float sum = 0.0f;
    for (int k = -kernelSize / 2; k <= kernelSize / 2; ++k) {
        long long srcIdx = idx + k;
        if (srcIdx >= 0 && srcIdx < sourceSize) {
            sum += source[srcIdx] * kernel[k];
        }
    }

    result[idx - kernelSize / 2] = sum;
}
