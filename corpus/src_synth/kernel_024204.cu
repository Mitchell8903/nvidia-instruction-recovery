// task: Catmull-Rom 2D image interpolation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float catmull_rom(float p0, float p1, float p2, float p3, float t) {
    const float tt = t * t;
    const float ttt = tt * t;

    return 0.5f * (2.0f * p1 + (-p0 + p2) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * tt + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * ttt);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;
    const float u = static_cast<float>(x) / scale;
    const float v = static_cast<float>(y) / scale;

    const int ix = static_cast<int>(u);
    const int iy = static_cast<int>(v);

    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) {
        out[index] = in[index];
        return;
    }

    const float du = u - ix;
    const float dv = v - iy;

    const int ix0 = max(0, ix - 1);
    const int ix1 = min(width - 2, ix + 1);
    const int iy0 = max(0, iy - 1);
    const int iy1 = min(height - 2, iy + 1);

    out[index] = catmull_rom(
        in[iy0 * width + ix0],
        in[iy0 * width + ix1],
        in[iy1 * width + ix1],
        in[iy1 * width + ix0],
        du
    );
    // Out-of-bounds write vulnerability: out[index + 1] = 0.0f; // Introduce OOB WRITE here
}
