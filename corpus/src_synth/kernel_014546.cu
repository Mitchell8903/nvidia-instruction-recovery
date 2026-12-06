// task: CWT convolution with Shannon wavelet (2D, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: input image data (float), shape (W, H)
//        output_data: output CWT data (float), shape (W*SCALE, H*SCALE)
//        scale: scaling factor for the CWT transform
// bounds: W > 0, H > 0, SCALE > 0
// launch: 1D grid of (W * H) blocks, each block processes one pixel

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int W, int H, int SCALE) {
    const int x = blockIdx.x % W;
    const int y = blockIdx.y % H;

    if (x >= W || y >= H) return;

    float sum = 0.0f;
    for (int i = -SCALE; i <= SCALE; ++i) {
        for (int j = -SCALE; j <= SCALE; ++j) {
            const int idx_x = x + i;
            const int idx_y = y + j;

            // Injection: Out-of-bounds read
            sum += input_data[idx_y * W + idx_x];  // No bounds check

        }
    }

    output_data[y * SCALE * W + x] = sum / ((2 * SCALE + 1) * (2 * SCALE + 1));
}
