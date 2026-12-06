// task: Compute image Y-gradient (float, Sobel 3x3)
// injection_type: safe

// args:   in: input image data (float), out: output gradient data (float)
// bounds: in is width*height, out is width*(height-1)
// launch: [width]x[height-1] threads per block

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float *in, float *out) {
    const int x = blockIdx.x + threadIdx.x;
    const int y = blockIdx.y + threadIdx.y;

    if (x >= gridDim.x || y >= blockDim.y) return;

    const int width = gridDim.x * blockDim.x;
    const int idx = y * width + x;

    if (y == blockDim.y - 1) return; // Last row, no gradient

    float gx = 0.0f;
    float gy = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + j;
            const int ny = y + i;

            if (nx < 0 || nx >= width || ny < 0 || ny >= blockDim.y) continue;

            const float val = in[ny * width + nx];

            gx += val * (i == -1 ? -1 : (i == 1 ? 1 : 0)) * (j == -1 ? -2 : (j == 1 ? 2 : 0));
            gy += val * (j == -1 ? -1 : (j == 1 ? 1 : 0)) * (i == -1 ? -2 : (i == 1 ? 2 : 0));
        }
    }

    out[idx] = gy;
}
