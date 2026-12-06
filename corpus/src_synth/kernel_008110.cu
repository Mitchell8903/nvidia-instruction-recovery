// task: Apply 3x3 custom convolution kernel to RGB float image (planar)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height, kernel: 9-element convolution kernel
// bounds: src must be at least width x height x 3 floats; dst must be at least width x height x 3 floats; kernel is always a 9-element array
// launch: (width + 2) / blockDim.x x (height + 2) / blockDim.y

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height, const float* kernel) {
    __shared__ float shared[3 * 3];
    int idx = threadIdx.x;
    int idy = threadIdx.y;

    // Load kernel elements into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            shared[(i + 1) * 3 + (j + 1)] = kernel[i * 3 + j];
        }
    }

    // Remove the synchronization barrier here to introduce WAR race
    // __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x < width && y < height) {
        float r = 0.0f, g = 0.0f, b = 0.0f;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int sx = x + i;
                int sy = y + j;

                // Bounds check for source image
                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                    r += src[(sy * width + sx) * 3] * shared[(i + 1) * 3 + (j + 1)];
                    g += src[(sy * width + sx) * 3 + 1] * shared[(i + 1) * 3 + (j + 1)];
                    b += src[(sy * width + sx) * 3 + 2] * shared[(i + 1) * 3 + (j + 1)];
                }
            }
        }

        // Swap the read and write order to introduce WAR race
        dst[(y * width + x) * 3 + 2] = b;
        dst[(y * width + x) * 3 + 1] = g;
        dst[(y * width + x) * 3] = r;
    }
}
