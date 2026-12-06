// task: JPEG 8x8 FDCT on grayscale images using texture memory for input (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in[0..63]: input grayscale image in 8x8 block, float format
// bounds: all indices are within [0, 63]
// launch: grid stride loop over all 8x8 blocks

extern "C" __global__ void kernel_entry(float* out, const float* __restrict__ in) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 8 || y >= 8) return;

    // Load input from texture memory
    float block[64];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int idx = y * 8 + x;
            block[idx] = in[idx];
        }
    }

    // Perform FDCT
    float fdct[64] = {0};
    for (int kx = 0; kx < 8; ++kx) {
        for (int ky = 0; ky < 8; ++ky) {
            float sum = 0;
            for (int u = 0; u < 8; ++u) {
                for (int v = 0; v < 8; ++v) {
                    sum += block[u * 8 + v] *
                           cos((2 * u + 1) * x * M_PI / 16) *
                           cos((2 * v + 1) * y * M_PI / 16);
                }
            }
            fdct[kx * 8 + ky] = sum;
        }
    }

    // Store output
    int out_idx = y * 8 + x;
    out[out_idx] = fdct[out_idx];
}
