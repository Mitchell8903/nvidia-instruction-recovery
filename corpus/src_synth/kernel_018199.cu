// task: Compute affine scale-space representation (float32, initial blur)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, scale_factor: float32 scale factor for blurring
// bounds: in and out have same dimensions (W, H)
// launch: 1D grid with block size of (Bx, By)

extern "C" __global__ void kernel_entry(float* in, float* out, float scale_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int W = blockDim.x * gridDim.x;
    int H = blockDim.y * gridDim.y;

    // Bounds check
    if (x >= W || y >= H) return;

    // Compute weighted sum for the blurred pixel value
    float weight_sum = 0.0f;
    float value_sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            // Bounds check
            if (nx >= W || ny >= H) continue;

            float weight = exp(-(i * i + j * j) / (2.0f * scale_factor * scale_factor));
            value_sum += in[ny * W + nx] * weight;
            weight_sum += weight;
        }
    }

    out[y * W + x] = value_sum / weight_sum;  // Missing __syncthreads()
}
