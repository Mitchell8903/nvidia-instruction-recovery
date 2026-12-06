// task: Apply 3x3 Gaussian blur for uint8_t image with wrap-around padding
// injection_type: safe

#include <cuda_runtime.h>

// args:   img: input image data, width: image width, height: image height, out: output image data
// bounds: width > 2, height > 2
// launch: (width + 1) / 32 * ((height + 1) / 32), 32, 32
extern "C" __global__ void kernel_entry(const unsigned char* img, int width, int height, unsigned char* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ unsigned char s_img[3][3];

        // Load with wrap-around padding
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int sx = (x + i + width) % width;
                int sy = (y + j + height) % height;
                s_img[i + 1][j + 1] = img[sy * width + sx];
            }
        }

        __syncthreads();

        // Apply Gaussian blur
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                sum += s_img[i + 1][j + 1] * 0.25f;
            }
        }

        // Store result
        out[y * width + x] = static_cast<unsigned char>(sum);
    }
}
