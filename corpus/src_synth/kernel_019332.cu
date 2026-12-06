// task: Rectification map generation (float, fisheye lens model)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_image: pointer to input image data, output_map: pointer to output rectified image map, width: image width, height: image height, focal_length: focal length of fisheye lens, center_x: x-coordinate of optical center, center_y: y-coordinate of optical center
// bounds: width > 0, height > 0, focal_length > 0
// launch: (width + 31) / 32, (height + 31) / 32

extern "C" __global__ void kernel_entry(float* src_image, float* output_map, int width, int height, float focal_length, float center_x, float center_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float u = x - center_x;
    const float v = y - center_y;

    const float r = sqrt(u * u + v * v);
    const float theta = atan2(v, u);

    const float rectified_u = focal_length * (r * cos(theta));
    const float rectified_v = focal_length * (r * sin(theta));

    const int output_x = __float2int_rd(rectified_u) + center_x; // Shifted by +1
    const int output_y = __float2int_rd(rectified_v) + center_y;

    if (output_x >= 0 && output_x < width && output_y >= 0 && output_y < height) {
        output_map[y * width + x] = src_image[output_y * width + output_x];
    } else {
        output_map[y * width + x] = 0.0f;
    }
}
