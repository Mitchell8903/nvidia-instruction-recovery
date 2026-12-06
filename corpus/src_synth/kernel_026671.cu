// task: Batched 8x8 DCT-II for 32x32 float images, excluding DC coefficient during storage
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int imageWidth, int imageHeight) {
    const int imgIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (imgIdx >= imageWidth) return;

    float block[64];
    int idx = imgIdx + threadIdx.y * imageWidth;

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            block[y * 8 + x] = input[idx + y * imageWidth + x];
        }
    }

    __syncthreads();

    float dct[64];
    for (int k = 0; k < 8; ++k) {
        dct[k] = 0.0f;
        for (int n = 0; n < 8; ++n) {
            dct[k] += block[n * 8 + k] * cos(M_PI / 16.0f * (2 * n + 1) * (k + 0.5));
        }
    }

    output[idx] = dct[1];
    output[idx + 32] = dct[2];
    output[idx + 64] = dct[3]; // OOB WRITE: access out of bounds
    output[idx + 96] = dct[4];
    output[idx + 128] = dct[5];
    output[idx + 160] = dct[6];
    output[idx + 192] = dct[7];
}
