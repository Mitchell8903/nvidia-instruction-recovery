// task: Sharpen image after decompression using unsharp mask (float, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_image: input image data, dest_image: output image data, width: image width, height: image height, kernel_size: size of the unsharp mask, strength: strength of the unsharp effect
// bounds: width and height are positive integers, kernel_size is an odd integer between 3 and 15, strength is a float between 0.0 and 1.0
// launch: grid stride loop, each thread processes one pixel

extern "C" __global__ void kernel_entry(float* src_image, float* dest_image, int width, int height, int kernel_size, float strength) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int half_kernel = kernel_size / 2;
        float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f;

        for (int i = -half_kernel; i <= half_kernel; ++i) {
            for (int j = -half_kernel; j <= half_kernel; ++j) {
                int px = x + i;
                int py = y + j;

                if (px >= 0 && px < width && py >= 0 && py < height) {
                    float pixel_r, pixel_g, pixel_b;
                    const float* src = &src_image[(py * width + px) * 3];
                    pixel_r = src[0];
                    pixel_g = src[1];
                    pixel_b = src[2];

                    sum_r += pixel_r;
                    sum_g += pixel_g;
                    sum_b += pixel_b;
                }
            }
        }

        const float avg_r = sum_r / (kernel_size * kernel_size);
        const float avg_g = sum_g / (kernel_size * kernel_size);
        const float avg_b = sum_b / (kernel_size * kernel_size);

        dest_image[(y * width + x) * 3] = src_image[(y * width + x) * 3] + strength * (src_image[(y * width + x) * 3] - avg_r); // WAW race
        dest_image[(y * width + x) * 3 + 1] = src_image[(y * width + x) * 3 + 1] + strength * (src_image[(y * width + x) * 3 + 1] - avg_g); // WAW race
        dest_image[(y * width + x) * 3 + 2] = src_image[(y * width + x) * 3 + 2] + strength * (src_image[(y * width + x) * 3 + 2] - avg_b); // WAW race
    }
}
