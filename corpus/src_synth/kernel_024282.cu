// task: Quintic bicubic 2D interpolation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values[4*4]: input values for bicubic interpolation
// bounds: values must be in global memory, accessible to all threads
// launch: (w, h) where w and h are grid dimensions, each thread processes one output pixel

extern "C" __global__ void kernel_entry(float* output, const float* values, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate interpolation weights
    float fx0 = 3.0f * x - 2.5f; float wx0 = (fx0 < 0.0f) ? fx0 * fx0 : fx0 * fx0 * fx0;
    float fx1 = fx0 + 1.0f;       float wx1 = (fx1 >= 3.0f) ? 0.0f : fx1 * fx1 * fx1 - fx1 * fx1;
    float fy0 = 3.0f * y - 2.5f; float wy0 = (fy0 < 0.0f) ? fy0 * fy0 : fy0 * fy0 * fy0;
    float fy1 = fy0 + 1.0f;       float wy1 = (fy1 >= 3.0f) ? 0.0f : fy1 * fy1 * fy1 - fy1 * fy1;

    // Clamp indices
    int ix0 = max(0, min(x - 1, width - 2));
    int ix1 = max(0, min(x + 1, width - 2));
    int iy0 = max(0, min(y - 1, height - 2));
    int iy1 = max(0, min(y + 1, height - 2));

    // Compute interpolated value
    float v = wx0 * wy0 * values[iy0 * width + ix0] +
              wx0 * wy1 * values[iy1 * width + ix0] +
              wx1 * wy0 * values[iy0 * width + ix1] +
              wx1 * wy1 * values[iy1 * width + ix1];

    output[y * width + x + 1] = v; // Out-of-bounds write
}
