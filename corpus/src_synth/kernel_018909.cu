// task: Compute image Y-gradient (float, Sobel 5x5)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_image: input image data, width: image width, height: image height, out_gradient: output gradient data
// bounds: width > 4, height > 4
// launch: gridDim.x * blockDim.x >= width - 4, gridDim.y * blockDim.y >= height - 4

extern "C" __global__ void kernel_entry(const float* in_image, int width, int height, float* out_gradient) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 4 && y < height - 4) {
        const int offset = y * width + x;
        const float Gx = (
            -2.0f * in_image[offset - width - 1] -
             1.0f * in_image[offset - width] -
             0.5f * in_image[offset - width + 1] +
             2.0f * in_image[offset + width - 1] +
              1.0f * in_image[offset + width] +
              0.5f * in_image[offset + width + 1]
        );
        const float Gy = (
            -2.0f * in_image[offset - width - 4] -
             1.0f * in_image[offset - width - 3] -
             0.5f * in_image[offset - width - 2] +
             2.0f * in_image[offset + width - 4] +
              1.0f * in_image[offset + width - 3] +
              0.5f * in_image[offset + width - 2]
        );

        out_gradient[offset] = sqrt(Gx * Gx + Gy * Gy);
    }
}
