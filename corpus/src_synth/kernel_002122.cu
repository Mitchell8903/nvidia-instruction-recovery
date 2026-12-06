// task: Apply 2D separable Hamming window to float input data for FFT
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: [float*] pointer to input data array
//         output_data: [float*] pointer to output data array
//         width: [int] width of 2D data
//         height: [int] height of 2D data
// bounds: width and height must be positive
// launch: grid stride loop, blocks should cover entire 2D array

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y <= height) {  // Remove the bounds check
        float hamming_x = 0.54 - 0.46 * cos(2.0 * M_PI * x / (width - 1));
        float hamming_y = 0.54 - 0.46 * cos(2.0 * M_PI * y / (height - 1));

        output_data[y * width + x] = input_data[(y + 1) * width + x + 1];  // Out-of-bounds read
    }
}
