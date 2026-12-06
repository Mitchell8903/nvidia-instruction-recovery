// task: Chromatic aberration simulation `float` out-of-place (color channel shift)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* input - input image data (R, G, B channels interleaved)
// bounds: width and height must be multiples of 32 for thread block size
// launch: grid dim: ((width + 31) / 32, (height + 31) / 32), block dim: (32, 32)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float shift_r, float shift_g, float shift_b) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long index = static_cast<long long>(y) * width + x;

    if (x >= width || y >= height) return;

    const float* in_row = input + index * 3;
    float* out_row = output + index * 3;

    int r_x = x + static_cast<int>(shift_r);
    int g_x = x + static_cast<int>(shift_g);
    int b_x = x + static_cast<int>(shift_b);

    if (r_x >= width) r_x -= width;
    if (g_x >= width) g_x -= width;
    if (b_x >= width) b_x -= width;

    out_row[0] = in_row[r_x];
    out_row[1] = in_row[g_x]; // Removed the if condition
    out_row[2] = in_row[b_x]; // Removed the if condition
}
