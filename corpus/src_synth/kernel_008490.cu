// task: Vignette effect (radial darkening) `float` in-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   image_data - input/output float array of size width*height
// bounds: width and height are positive integers
// launch: 1 block per row, 32 threads per block; grid x and y match image dimensions

extern "C" __global__ void kernel_entry(float* image_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float center_x = static_cast<float>(width - 1) / 2.0f;
    const float center_y = static_cast<float>(height - 1) / 2.0f;
    const float radius_squared = center_x * center_x + center_y * center_y;

    const float dx = x - center_x;
    const float dy = y - center_y;
    const float distance_squared = dx * dx + dy * dy;

    const float factor = 1.0f - sqrt(distance_squared / radius_squared);
    image_data[y * width + x] *= factor; // OOB write: access one past the end
}
