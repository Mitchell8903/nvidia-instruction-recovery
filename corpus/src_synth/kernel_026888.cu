// task: Extract 8x8 DCT coefficients (excluding DC) and compute entropy for pHash variant
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input image data, width: Image width, height: Image height
// bounds: width * height must be divisible by 64
// launch: (width / 8) x (height / 8)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 8 || y >= height / 8) return;

    __shared__ float dct[64];
    long long idx = y * (width / 8) + x;

    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            dct[i * 8 + j] = input[idx * 64 + i * width + j];
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence

    float entropy = 0.0f;
    for (int i = 1; i < 8; ++i) {
        for (int j = 1; j < 8; ++j) {
            if (dct[i * 8 + j] != 0.0f) {
                entropy -= dct[i * 8 + j] * log2(fabs(dct[i * 8 + j]));
            }
        }
    }

    output[idx] = entropy;
}
