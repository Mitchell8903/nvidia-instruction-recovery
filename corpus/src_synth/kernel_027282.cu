// task: Compute 2D Forward Haar Wavelet Transform for 3D volume slice (float, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - input volume slice (global memory), output_data - output wavelet coefficients (global memory), width - width of the volume slice, height - height of the volume slice
// bounds: width and height must be powers of 2 for correct operation
// launch: gridDim.x = ceil(width / 32), blockDim.x = 32; gridDim.y = ceil(height / 16), blockDim.y = 16

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Compute 2D Forward Haar Wavelet Transform
    float a11 = input_data[y * width + x];
    float a12 = input_data[(y + height / 2) * width + x];
    float a21 = input_data[y * width + (x + width / 2)];
    float a22 = input_data[(y + height / 2) * width + (x + width / 2)];

    float b11 = (a11 + a12) / sqrt(2.0f);
    float b12 = (a11 - a12) / sqrt(2.0f);
    float b21 = (a21 + a22) / sqrt(2.0f);
    float b22 = (a21 - a22) / sqrt(2.0f);

    output_data[y * width + x] = b11;
    output_data[(y + height / 4) * width + x] = b12; // OOB write here
    output_data[(y + height / 2) * width + x] = b21;
    output_data[(y + (3 * height / 4)) * width + x] = b22;
}
