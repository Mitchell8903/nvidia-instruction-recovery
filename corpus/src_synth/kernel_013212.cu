// task: Compute image maximum pixel value for RGBA image (float4)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* rgba_image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float max_value = 0.0f;
    for (int c = 0; c < 4; ++c) {
        if (rgba_image[y * width + x].x > max_value) {
            max_value = rgba_image[y * width + x].x;
        }
        if (rgba_image[y * width + x].y > max_value) {
            max_value = rgba_image[y * width + x].y;
        }
        if (rgba_image[y * width + x].z > max_value) {
            max_value = rgba_image[y * width + x].z;
        }
        if (rgba_image[y * width + x].w > max_value) {
            max_value = rgba_image[y * width + x].w;
        }
    }

    rgba_image[y * width + x] = make_float4(max_value, 0.0f, 0.0f, 0.0f);
}
