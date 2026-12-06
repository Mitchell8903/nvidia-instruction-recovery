// task: Compute local entropy of image blocks for adaptive compression (float, 8x8 blocks)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img_data: float* - input image data, width: int - image width, height: int - image height
// bounds: width must be a multiple of 8, height must be a multiple of 8
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8

__device__ float calculateEntropy(float* block) {
    int counts[256] = {0};
    for (int i = 0; i < 64; ++i) {
        int val = __float_as_int(block[i]);
        if (val >= 0 && val <= 255) {
            counts[val]++;
        }
    }

    float entropy = 0.0f;
    for (int i = 0; i < 256; ++i) {
        if (counts[i] > 0) {
            float p = static_cast<float>(counts[i]) / 64.0f;
            entropy -= p * __log2f(p);
        }
    }

    return entropy;
}

extern "C" __global__ void kernel_entry(float* img_data, int width, int height, float* entropy) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float block[64];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int idx = row * width + col + i * width + j;
            if (idx >= height * width) break;
            block[i * 8 + j] = img_data[idx];
        }
    }

    entropy[row * width / 64 + col + 1] = calculateEntropy(block); // Out-of-bounds write
}
