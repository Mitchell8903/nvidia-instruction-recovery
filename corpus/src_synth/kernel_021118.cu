// task: Apply a color filter to an observation image (int8, bitwise ops)
// injection_type: safe

#include <cuda_runtime.h>

// args:   observation: input image data, width: int8_t*, width of the image, height: int8_t*, height of the image, filter: int8_t*, 3x3 color filter matrix
// bounds: width > 0, height > 0, filter is a valid 3x3 int8_t matrix
// launch: (width + 255) / 256, (height + 255) / 256

extern "C" __global__ void kernel_entry(int8_t* observation, int width, int height, int8_t* filter) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ int8_t shared_filter[9];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                shared_filter[i * 3 + j] = filter[i * 3 + j];
            }
        }

        __syncthreads();

        int8_t new_pixel = 0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const int nx = x + j;
                const int ny = y + i;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    new_pixel += observation[ny * width + nx] * shared_filter[(i + 1) * 3 + (j + 1)];
                }
            }
        }

        observation[y * width + x] = new_pixel;
    }
}
