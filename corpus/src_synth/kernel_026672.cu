// task: Extract 8x8 DCT coefficients (excluding DC) and compute geometric mean for pHash (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_image[0]: input image, float[width * height], bounds: [0, width*height-1]
// bounds: width=64, height=64
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32
extern "C" __global__ void kernel_entry(float* input_image, float* output_phash) {
    const int width = 64;
    const int height = 64;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width * height) return;

    // Extract DCT coefficients (excluding DC)
    float dct_coeffs[8][8];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int row = idx / width;
            int col = idx % width;
            dct_coeffs[i][j] = input_image[(row * 8 + i) * width + (col * 8 + j)];
        }
    }

    // Compute geometric mean
    float product = 1.0f;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            product *= dct_coeffs[i][j];
        }
    }

    // Geometric mean
    float geometric_mean = pow(product, 1.0f / (8 * 8));

    // WAW data race vulnerability: remove atomicExch guard
    output_phash[idx] = geometric_mean;  // This line is modified to introduce a WAW race
}
