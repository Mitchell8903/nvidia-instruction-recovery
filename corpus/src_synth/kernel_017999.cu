// task: Compute Sobel direction (half, shared memory tiled)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_image: pointer to input image data, width: width of the image in pixels, height: height of the image in pixels, output_directions: pointer to output direction data
// bounds: width and height must be multiples of 16
// launch: gridDim.x = (width + 15) / 16, gridDim.y = (height + 15) / 16, blockDim.x = 16, blockDim.y = 16

__device__ float compute_sobel_direction(float dx, float dy) {
    return atan2f(dy, dx);
}

extern "C" __global__ void kernel_entry(char* input_image, int width, int height, char* output_directions) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        __shared__ float dx_sh[17][17];
        __shared__ float dy_sh[17][17];

        // Load data into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (idx + j >= 0 && idx + j < width && idy + i >= 0 && idy + i < height) {
                    dx_sh[i + 1][j + 1] = input_image[(idy + i) * width + (idx + j)];
                    dy_sh[i + 1][j + 1] = input_image[(idy + i) * width + (idx + j)];
                } else {
                    dx_sh[i + 1][j + 1] = 0.0f;
                    dy_sh[i + 1][j + 1] = 0.0f;
                }
            }
        }

        __syncthreads();

        // Compute Sobel direction
        float dx = dx_sh[0][0] * -1.0f + dx_sh[2][0] * 1.0f +
                   dx_sh[0][1] * -2.0f + dx_sh[2][1] * 2.0f +
                   dx_sh[0][2] * -1.0f + dx_sh[2][2] * 1.0f;

        float dy = dy_sh[0][0] * -1.0f + dy_sh[0][2] * 1.0f +
                   dy_sh[1][0] * -2.0f + dy_sh[1][2] * 2.0f +
                   dy_sh[2][0] * -1.0f + dy_sh[2][2] * 1.0f;

        // Store result (out-of-bounds write)
        output_directions[idy * width + idx + 1] = compute_sobel_direction(dx, dy); // Out-of-bounds write
    }
}
