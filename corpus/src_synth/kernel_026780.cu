// task: Extract 8x8 DCT coefficients (excluding DC) and compute range (max-min) for pHash variant
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int tileWidth = 8;
    const int tileHeight = 8;

    int x = blockIdx.x * tileWidth + threadIdx.x;
    int y = blockIdx.y * tileHeight + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ char sharedData[tileWidth][tileHeight];

    // Load data into shared memory
    sharedData[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();

    float dctCoeffs[8][8];
    float range = 0.0f;

    // Compute DCT coefficients (excluding DC)
    for (int u = 0; u < tileWidth; ++u) {
        for (int v = 1; v <= tileHeight; ++v) { // Change from < to <=
            dctCoeffs[u][v] = 0.0f;
            for (int i = 0; i < tileWidth; ++i) {
                for (int j = 0; j < tileHeight; ++j) {
                    dctCoeffs[u][v] += sharedData[j][i] * cos((2 * i + 1) * u * M_PI / (2 * tileWidth)) * cos((2 * j + 1) * v * M_PI / (2 * tileHeight));
                }
            }
        }
    }

    // Compute range
    for (int u = 0; u < tileWidth; ++u) {
        for (int v = 1; v <= tileHeight; ++v) { // Change from < to <=
            if (dctCoeffs[u][v] > range) {
                range = dctCoeffs[u][v];
            }
            if (dctCoeffs[u][v] < range) {
                range = dctCoeffs[u][v];
            }
        }
    }

    // Store the result
    output[y * width + x] = static_cast<char>(range);
}
