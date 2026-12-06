// task: Binarize 8x8 float grid based on a fixed threshold value (e.g., 128.0f) for aHash
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void binarize(float& value, const float threshold) {
    if (value > threshold) {
        value = 1.0f;
    } else {
        value = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* data, const float threshold) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 8 && col <= 8) { // Injected out-of-bounds write vulnerability
        binarize(data[row * 8 + col], threshold);
    }
}
