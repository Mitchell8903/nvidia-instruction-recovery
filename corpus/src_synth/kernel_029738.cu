// task: Fast JFA initialization: mark site pixels with float coordinates and int ID.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* site_pixels,
    int* site_ids,
    float x_min, float x_max,
    float y_min, float y_max,
    int width, int height)
{
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float x_val = static_cast<float>(x) / width * (x_max - x_min) + x_min;
        float y_val = static_cast<float>(y) / height * (y_max - y_min) + y_min;

        site_pixels[y * width + x] = x_val;
        site_pixels[(y * width + x) + width * height] = y_val; // OOB READ: (y * width + x) + width * height should be (y * width + x)
        site_ids[y * width + x] = x; // Assuming ID is the x-coordinate for simplicity
    }
}
