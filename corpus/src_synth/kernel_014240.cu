// task: 2D forward Haar DWT with fused hard thresholding of coefficients (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input/output array, N: size of the array
// bounds: N is a power of two
// launch: gridDim.x * blockDim.x must be at least N/2
extern "C" __global__ void kernel_entry(float* data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    float a = data[idx * 2];
    float b = data[idx * 2 + 1];

    // Perform the Haar transform
    data[idx * 2] = (a + b) * 0.5f;
    data[idx * 2 + 1] = (b - a) * 0.5f;

    // Apply hard thresholding
    if (fabs(data[idx * 2]) < 1.0f) {
        data[idx * 2] = 0.0f;
    }
    if (fabs(data[idx * 2 + 1]) < 1.0f) {
        data[idx * 2 + 1] = 0.0f;
    }
}
