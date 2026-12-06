// task: Bilinear 2D interpolation with multiple input source images (blended output)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_images: array of input images [in], weights: blend weights [in], out_image: output image [out]
// bounds: src_images and weights have same dimensions, out_image is compatible with src_images[0]
// launch: grid size (x, y) should match dimensions of the output image
extern "C" __global__ void kernel_entry(char* const* src_images, float* weights, char* out_image, int width, int height, int channels) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int i = 0; i < sizeof(src_images) / sizeof(src_images[0]); ++i) {
        long long idx = y * width + x;
        char* src_image = src_images[i];
        if (src_image[idx] >= 0 && src_image[idx] <= 255) {
            out_image[y * width + x] = static_cast<char>(weights[i] * src_image[idx]);
            out_image[y * width + x + channels] = static_cast<char>(weights[i] * src_image[idx]);
            out_image[y * width + x + 2 * channels] = static_cast<char>(weights[i] * src_image[idx]);
        }
    }
}
