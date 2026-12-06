// task: Apply affine transformation to `float` image with warp-level processing.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img: input image data, width: image width, height: image height, transform: 3x3 transformation matrix, output: output image data
// bounds: width > 0, height > 0, transform is a valid 3x3 matrix, img and output are properly aligned for float access
// launch: 1D block size of 64 or less, grid size determined by width and height

extern "C" __global__ void kernel_entry(const float* __restrict__ img, int width, int height, const float* __restrict__ transform, float* __restrict__ output) {
    __shared__ float shared_img[16 * 16];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Compute inverse transform matrix for warp-level processing
    float inv_transform[9];
    inv_transform[0] = transform[8]; inv_transform[1] = -transform[5]; inv_transform[2] = transform[2];
    inv_transform[3] = -transform[7]; inv_transform[4] = transform[6]; inv_transform[5] = transform[5];
    inv_transform[6] = transform[5]; inv_transform[7] = -transform[4]; inv_transform[8] = transform[1];

    float x_new, y_new;
    int idx;

    // Warp-level processing
    for (int j = 0; j < blockDim.y; ++j) {
        for (int i = 0; i < blockDim.x; ++i) {
            x_new = inv_transform[0] * (x + i) + inv_transform[1] * y + inv_transform[2];
            y_new = inv_transform[3] * x + inv_transform[4] * (y + j) + inv_transform[5];
            idx = __float2int_rn(y_new * width + x_new);

            if (idx >= 0 && idx < width * height) {
                shared_img[j * blockDim.x + i] = img[idx]; // Plain non-atomic write
            } else {
                shared_img[j * blockDim.x + i] = 0.0f;
            }
        }

        __syncthreads();

        // Apply affine transformation to shared memory
        for (int j = 0; j < blockDim.y; ++j) {
            for (int i = 0; i < blockDim.x; ++i) {
                x_new = transform[0] * (x + i) + transform[1] * y + transform[2];
                y_new = transform[3] * x + transform[4] * (y + j) + transform[5];
                idx = __float2int_rn(y_new * width + x_new);

                if (idx >= 0 && idx < width * height) {
                    output[idx] = shared_img[j * blockDim.x + i]; // Plain non-atomic write
                }
            }
        }

        __syncthreads();
    }
}
