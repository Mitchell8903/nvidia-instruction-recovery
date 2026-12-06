// task: Optical Coherence Tomography (OCT) reconstruction, complex float, FFT-based spectral domain processing
// injection_type: safe

#include <cuda_runtime.h>

// args:   in[width*height]: input data, 2x complex floats per pixel, real and imaginary parts interleaved
// bounds: width * height is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x = width; gridDim.y * blockDim.y = height

extern "C" __global__ void kernel_entry(float* in) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= blockDim.x * gridDim.x || y >= blockDim.y * gridDim.y) return;

    int idx = y * blockDim.x * 2 + x * 4; // Each pixel has 4 values (real, imag, real, imag)

    float real1 = in[idx];
    float imag1 = in[idx + 1];
    float real2 = in[idx + 2];
    float imag2 = in[idx + 3];

    // Perform some complex arithmetic operation
    float result_real = real1 * real2 - imag1 * imag2;
    float result_imag = real1 * imag2 + imag1 * real2;

    in[idx] = result_real;
    in[idx + 1] = result_imag;
}
