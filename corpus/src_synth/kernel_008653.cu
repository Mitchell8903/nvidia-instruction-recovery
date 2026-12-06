// task: Fisheye lens correction (float, radial distortion, backward map)
// injection_type: safe

#include <cuda_runtime.h>

// args:   img_out: output image data, img_in: input image data, center_x: x coordinate of the fisheye center, center_y: y coordinate of the fisheye center, k1: radial distortion coefficient, width: width of the image, height: height of the image
// bounds: width and height are positive integers; center_x and center_y are within [0, width) and [0, height)
// launch: 1D block with blockDim.x == 32, gridDim.x * blockDim.x >= width
extern "C" __global__ void kernel_entry(float* img_out, const float* img_in, float center_x, float center_y, float k1, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        for (int y = 0; y < height; ++y) {
            float dx = x - center_x;
            float dy = y - center_y;
            float r2 = dx * dx + dy * dy;
            float scale = 1.0f / (1.0f + k1 * r2);
            float x_new = center_x + scale * dx;
            float y_new = center_y + scale * dy;

            int x_idx = __float2int_rz(x_new);
            int y_idx = __float2int_rz(y_new);

            if (x_idx >= 0 && x_idx < width && y_idx >= 0 && y_idx < height) {
                img_out[y * width + x] = img_in[y_idx * width + x_idx];
            } else {
                img_out[y * width + x] = 0.0f; // Background value
            }
        }
    }
}
