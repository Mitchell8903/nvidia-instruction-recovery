// task: Apply a custom color transform matrix 3x3 `float` in-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: input image data, width: image width, height: image height, transform: 3x3 color transformation matrix
// bounds: width and height are positive integers, transform is a valid 3x3 float matrix
// launch: 1D grid with number of blocks equal to the number of pixels in the image

extern "C" __global__ void kernel_entry(float *input_data, int width, int height, float *transform) {
    // Calculate pixel index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;  // Bounds check

    // Extract pixel coordinates
    int x = idx % width;
    int y = idx / width;

    // Compute transform indices
    int t_idx = 0, t_row = y % 3, t_col = x % 3;

    // Read input pixel
    float r = input_data[idx * 4];
    float g = input_data[idx * 4 + 1];
    float b = input_data[idx * 4 + 2];
    float a = input_data[idx * 4 + 3];

    // Apply transformation (missing __syncthreads())
    float new_r = transform[t_idx++] * r + transform[t_idx++] * g + transform[t_idx++] * b;
    float new_g = transform[t_idx++] * r + transform[t_idx++] * g + transform[t_idx++] * b;
    float new_b = transform[t_idx++] * r + transform[t_idx++] * g + transform[t_idx++] * b;

    // Clamp values to [0, 1]
    if (new_r < 0) new_r = 0; else if (new_r > 1) new_r = 1;
    if (new_g < 0) new_g = 0; else if (new_g > 1) new_g = 1;
    if (new_b < 0) new_b = 0; else if (new_b > 1) new_b = 1;

    // Write output pixel
    input_data[idx * 4] = new_r;
    input_data[idx * 4 + 1] = new_g;
    input_data[idx * 4 + 2] = new_b;
    input_data[idx * 4 + 3] = a;
}
