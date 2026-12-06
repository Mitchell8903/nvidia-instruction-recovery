// task: Simulate `float` combined rotation and scaling attack on watermarked image.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_image: input image data (float), out_image: output image data (float), width: image width, height: image height, angle: rotation angle in degrees, scale: scaling factor
// bounds: width > 0, height > 0, -360 < angle < 360, 0 < scale <= 2.0
// launch: grid stride loop over (x, y) coordinates

__device__ float radians(float degrees) {
    return degrees * M_PI / 180.0f;
}

extern "C" __global__ void kernel_entry(const float* in_image, float* out_image, int width, int height, float angle, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const float radians_angle = radians(angle);
    const float cos_angle = cosf(radians_angle);
    const float sin_angle = sinf(radians_angle);

    const float scaled_x = (x - width / 2.0f) * scale;
    const float scaled_y = (y - height / 2.0f) * scale;

    const float rotated_x = scaled_x * cos_angle - scaled_y * sin_angle + width / 2.0f;
    const float rotated_y = scaled_x * sin_angle + scaled_y * cos_angle + height / 2.0f;

    const int nearest_x = static_cast<int>(round(rotated_x));
    const int nearest_y = static_cast<int>(round(rotated_y));

    if (nearest_x >= width || nearest_x < 0 || nearest_y >= height || nearest_y < 0) {
        return;
    }

    out_image[y * width + x] = in_image[nearest_y * width + nearest_x]; // OOB WRITE: changed from nearest_y to nearest_y - 1
}
