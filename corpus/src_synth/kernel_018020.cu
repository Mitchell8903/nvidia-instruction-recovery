// task: Compute Prewitt magnitude (float32, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: (width + 255) / 256, (height + 255) / 256

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float gx = 0.0f, gy = 0.0f;

    // Prewitt filters
    for (int i = -1; i <= 2; ++i) { // changed to i <= 2
        for (int j = -1; j <= 2; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            float pixel = input[ny * width + nx]; // unchanged
            gx += ((i == -1 ? -1.0f : (i == 1 ? 1.0f : 0.0f)) * (j == -1 ? -1.0f : (j == 1 ? 1.0f : 0.0f)));
            gy += ((j == -1 ? -1.0f : (j == 1 ? 1.0f : 0.0f)) * (i == -1 ? -1.0f : (i == 1 ? 1.0f : 0.0f)));
        }
    }

    output[y * width + x] = sqrt(gx * gx + gy * gy);
}
