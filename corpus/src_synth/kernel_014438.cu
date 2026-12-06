// task: 2D inverse Bior1.5 DWT column-wise on float data (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input data array, out: output data array, w: width, h: height
// bounds: w and h must be powers of 2 and >= 4
// launch: grid: (h/8, w), block: (8, w)
extern "C" __global__ void kernel_entry(float* in, float* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= w) return;

    const int stride = 2;
    for (int y = blockIdx.y * blockDim.y; y < h; y += blockDim.y) {
        if (y >= h) break;

        float a0 = in[y * w + x];
        float a1 = in[(y + stride) * w + x];

        float c0 = 0.5f * (a0 - a1);
        float d0 = 0.5f * (-a0 - a1);

        out[y * w + x] = a0 + d0;
        out[(y + h / stride) * w + x] = a1 - c0;
    }
}
