// task: Generate luminance DC difference array (int, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_input: input image data in RGB format, h_width: width of the image, h_height: height of the image
// bounds: h_width and h_height must be positive integers
// launch: gridDim.x * blockDim.x >= h_width, gridDim.y * blockDim.y >= h_height

__device__ __forceinline__ int rgbToLuma(int r, int g, int b) {
    return (int)(0.2989f * r + 0.5870f * g + 0.1140f * b);
}

extern "C" __global__ void kernel_entry(char* d_input, int h_width, int h_height, char* d_output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= h_width || idy >= h_height) return;

    const int r = d_input[3 * (idy * h_width + idx)];
    const int g = d_input[3 * (idy * h_width + idx) + 1];
    const int b = d_input[3 * (idy * h_width + idx) + 2];

    const int luma = rgbToLuma(r, g, b);

    d_output[idy * h_width + idx] = (char)(luma); // Original line
    // d_output[idy * h_width + idx + 1] = (char)(luma); // Injected out-of-bounds write
}
