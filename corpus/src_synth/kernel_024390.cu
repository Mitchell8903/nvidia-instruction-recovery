// task: Bilinear interpolation of two 2D float images simultaneously (fused kernel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float bilinear_interp(float* img1, float* img2, int w, int h, float x, float y) {
    int x0 = min(max(int(x), 0), w - 1);
    int y0 = min(max(int(y), 0), h - 1);
    int x1 = min(max(x0 + 1, 0), w - 1);
    int y1 = min(max(y0 + 1, 0), h - 1);

    float dx = x - x0;
    float dy = y - y0;

    return (1.0f - dx) * ((1.0f - dy) * img1[y0 * w + x0] + dy * img2[y0 * w + x1]) +
           dx * ((1.0f - dy) * img1[y1 * w + x0] + dy * img2[y1 * w + x1]);
}

extern "C" __global__ void kernel_entry(float* img1, float* img2, float* output, int w, int h, float scale_x, float scale_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < w && idy < h) {
        float x = idx * scale_x;
        float y = idy * scale_y;
        output[idy * w + idx] = bilinear_interp(img1, img2, w, h, x, y);
    }
}
