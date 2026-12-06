// task: Compute 16x16 dHash for a batch of 1000 32x32 uint8_t images, storing gradients in a texture object
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* images, float* gradients, int batch_size) {
    const int image_width = 32;
    const int image_height = 32;
    const int block_size_x = 16;
    const int block_size_y = 16;

    const int img_idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int img_start = img_idx * image_width * image_height;

    if (img_idx >= batch_size) {
        return;
    }

    for (int row = 0; row < image_height - 1; ++row) {
        for (int col = 0; col < image_width - 1; ++col) {
            const int px1 = images[img_start + row * image_width + col];
            const int px2 = images[img_start + row * image_width + col + 1];
            const int py1 = images[img_start + (row + 1) * image_width + col];
            const int py2 = images[img_start + (row + 1) * image_width + col + 1];

            float grad_x = px2 - px1;
            float grad_y = py2 - py1;

            const int grad_idx = img_idx * (image_width - 1) * (image_height - 1) + row * (image_width - 1) + col;
            gradients[grad_idx] = sqrt(grad_x * grad_x + grad_y * grad_y);
        }
    }
}
