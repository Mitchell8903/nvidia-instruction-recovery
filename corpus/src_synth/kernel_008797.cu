// task: Inverse Fast Fourier Transform (IFFT) 1D row-wise (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int width) {
    // bounds: 0 <= x < width
    long long x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x >= width) return;

    // Perform IFFT on the row
    float sum_real = 0.0f;
    float sum_imag = 0.0f;
    for (int k = 0; k < width; ++k) {
        long long index = x * width + k;
        float angle = -2.0f * M_PI * k / width * x;
        sum_real += data[index] * cos(angle);
        sum_imag -= data[index] * sin(angle);
    }

    // Store the result
    data[x * width] = sum_real;
    data[x * width + 1] = sum_imag;
}
