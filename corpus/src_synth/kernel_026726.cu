// task: Extract 8x8 DCT coefficients (excluding DC) and compute max value for pHash variant
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, float* output, int width, int height) {
    const int tile_size = 8;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ char tile[tile_size][tile_size];
    long long pos = (idy * width + idx);

    for (int y = 0; y < tile_size; ++y) {
        for (int x = 0; x < tile_size; ++x) {
            if (pos + y * width + x >= width * height) break;
            tile[y][x] = input[pos + y * width + x];
        }
    }

    __syncthreads();

    float dct[64] = {0};
    for (int k = 0; k < 8; ++k) {
        if (threadIdx.x % 2 == 0) { // Divergent thread
            for (int u = 0; u < 8; ++u) {
                for (int v = 0; v < 8; ++v) {
                    float sum = 0;
                    for (int x = 0; x < 8; ++x) {
                        for (int y = 0; y < 8; ++y) {
                            sum += tile[x][y] * cosf((2 * x + 1) * u * M_PI / 16) * cosf((2 * y + 1) * v * M_PI / 16);
                        }
                    }
                    dct[k * 8 + u] += sum;
                }
            }
        } else {
            for (int u = 0; u < 8; ++u) {
                for (int v = 0; v < 8; ++v) {
                    float sum = 0;
                    for (int x = 0; x < 8; ++x) {
                        for (int y = 0; y < 8; ++y) {
                            sum += tile[x][y] * cosf((2 * x + 1) * u * M_PI / 16) * cosf((2 * y + 1) * v * M_PI / 16);
                        }
                    }
                    dct[k * 8 + v] += sum; // Different loop index causing divergence
                }
            }
        }
    }

    __syncthreads();

    float max_val = -INFINITY;
    for (int i = 0; i < 64; ++i) {
        if (dct[i] > max_val) max_val = dct[i];
    }

    output[idy * width / tile_size + idx] = max_val;
}
