// task: Warp-level bicubic interpolation on a 1D scanline (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_ptr: pointer to input data (float), output_ptr: pointer to output data (float), width: width of the input array, height: height of the input array, x: x-coordinate in output, y: y-coordinate in output
// bounds: 0 <= x < width*height, 0 <= y < width*height
// launch: width*height threads, 1 block

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int width, int height, float x, float y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int xi = static_cast<int>(x);
    int yi = static_cast<int>(y);
    float tx = x - xi;
    float ty = y - yi;

    __shared__ float sdata[4*4];

    // Load surrounding pixels
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int x_idx = xi + i - 1;
            int y_idx = yi + j - 1;
            if (x_idx >= 0 && x_idx < width && y_idx >= 0 && y_idx < height) {
                sdata[(i*2+j)*4] = input_ptr[y_idx * width + x_idx];
            } else {
                sdata[(i*2+j)*4] = 0.0f; // Handle out-of-bounds by setting to zero
            }
        }
    }

    // Remove the syncthreads() barrier here

    float output_val = 0.0f;

    // Bicubic interpolation
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            float tix = tx * (i + 1);
            float tiy = ty * (j + 1);
            output_val += sdata[(i*2+j)*4] *
                (-tiy * (tx - tix) +
                 tiy * (tix - 3.0f * (tx - tix) + 3.0f * (tx - tix)) -
                 tiy * ((tx - tix) - 3.0f * (tx - tix) + 2.0f));
        }
    }

    output_ptr[idx] = output_val;
}
