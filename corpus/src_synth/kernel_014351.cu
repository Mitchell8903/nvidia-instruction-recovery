// task: Hard thresholding of 1D wavelet coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    if (data[idx] > threshold) {
        data[idx] = 1.0f;
    } else if (data[idx] < -threshold) {
        data[idx] = -1.0f;
    } else {
        data[idx] = 0.0f;
    }
    // Introduce out-of-bounds read
    float oob_value = data[idx + 1]; // Shift read index by +1
}
