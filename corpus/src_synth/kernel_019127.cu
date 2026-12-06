// task: Flow field Gaussian smoothing (float, 5x5 kernel)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, output: smoothed image data, width: image width, height: image height
// bounds: input and output must be at least 3x3 pixels larger than specified width and height to avoid boundary issues
// launch: 1D grid with block size of (16, 16)
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weight_sum = 0.0f;

        for (int ky = -2; ky <= 2; ++ky) {
            for (int kx = -2; kx <= 2; ++kx) {
                const int nx = x + kx;
                const int ny = y + ky;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    const float weight = expf(-(kx * kx + ky * ky) / 8.0f);
                    sum += input[ny * width + nx] * weight;
                    weight_sum += weight;
                }
            }
        }

        output[y * width + x + 1] = sum / weight_sum; // Out-of-bounds write
    }
}
