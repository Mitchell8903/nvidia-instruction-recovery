// task: Bilinear image interpolation (float, 3-channel RGB)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float bilinear_interpolate(float x, float y, const float* img_data, int width, int height) {
    int x0 = static_cast<int>(x);
    int y0 = static_cast<int>(y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    // Clamp to image bounds
    x0 = max(0, min(x0, width - 1));
    x1 = max(0, min(x1, width - 1));
    y0 = max(0, min(y0, height - 1));
    y1 = max(0, min(y1, height - 1));

    float dx = x - x0;
    float dy = y - y0;

    // Sample pixels
    float p00 = img_data[y0 * width + x0];
    float p01 = img_data[y1 * width + x0];
    float p10 = img_data[y0 * width + x1];
    float p11 = img_data[y1 * width + x1];

    // Interpolate
    return (1 - dx) * ((1 - dy) * p00 + dy * p01) + dx * ((1 - dy) * p10 + dy * p11);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width_in, int height_in, int width_out, int height_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width_out * height_out)) {
        float x = static_cast<float>(threadIdx.x) / (width_out - 1.0f);
        float y = static_cast<float>(blockIdx.y * blockDim.y + threadIdx.y) / (height_out - 1.0f);

        // Calculate pixel value using bilinear interpolation
        float r = bilinear_interpolate(x, y, input, width_in, height_in);
        float g = bilinear_interpolate(x + 1.0f / width_out, y, input, width_in, height_in);
        float b = bilinear_interpolate(x, y + 1.0f / height_out, input, width_in, height_in);

        // Assign to output
        output[idx] = r;
        output[idx] = g; // WAW data race here: multiple threads write to the same memory address
        output[idx] = b;
    }
}
