// task: Lens distortion correction (barrel distortion) `float` out-of-place (bilinear)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input image data, width: Image width, height: Image height, k1: Distortion coefficient 1, k2: Distortion coefficient 2, output: Output image data
// bounds: Input and output arrays must be allocated with dimensions (width x height)
// launch: Grid stride loop, block size 32x32

extern "C" __global__ void kernel_entry(float* input, int width, int height, float k1, float k2, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float cx = width / 2.0f;
    const float cy = height / 2.0f;

    float dx = x - cx;
    float dy = y - cy;
    float r2 = dx * dx + dy * dy;

    if (r2 > 1e-6) {
        float r = sqrt(r2);
        float distortion_factor = 1.0f + k1 * r2 + k2 * r2 * r2;
        dx *= distortion_factor;
        dy *= distortion_factor;

        dx += cx;
        dy += cy;
    }

    if (dx >= 0 && dx < width && dy >= 0 && dy < height) {
        const int idx_in = y * width + x;
        const int idx_out = static_cast<int>(dy) * width + static_cast<int>(dx);
        
        // Inject barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }

        output[idx_out] = input[idx_in];
    }
}
