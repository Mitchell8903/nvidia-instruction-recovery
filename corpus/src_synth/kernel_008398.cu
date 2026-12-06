// task: Shear image vertically `float` out-of-place using texture memory (bilinear)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_image: input image data, output_image: output image data, width: image width, height: image height, shear_factor: vertical shear factor
// bounds: width > 0, height > 0, abs(shear_factor) <= 1.0
// launch: (width + 255) / 256, height

extern "C" __global__ void kernel_entry(float* src_image, float* output_image, int width, int height, float shear_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float src_y = y - x * shear_factor;
        __syncthreads();  // Removed to introduce race condition
        float src_x0 = floorf(src_y);
        float src_x1 = ceilf(src_y);

        float t0 = fminf(fmaxf(src_x0, 0.0f), width - 1.0f);
        float t1 = fminf(fmaxf(src_x1, 0.0f), width - 1.0f);

        output_image[y * width + x] = (1.0f - fmodf(src_y, 1.0f)) * src_image[(int)t0 * width + x] + 
                                        fmodf(src_y, 1.0f) * src_image[(int)t1 * width + x];
    }
}
