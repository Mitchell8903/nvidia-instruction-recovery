// task: Extract `float` watermark from quaternion Fourier transform domain.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input_quaternion, float *output_watermark, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;
    float real_part = input_quaternion[idx * 4];
    float imag_part = input_quaternion[idx * 4 + 1];

    // Extract the watermark using the magnitude of the quaternion
    output_watermark[idx + 1] = sqrt(real_part * real_part + imag_part * imag_part); // OOB write here
}
