// task: Quantize 8x8 block of coefficients to int8 data type (JPEG-style)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *coeffs, char *out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    float coeff = coeffs[idx];

    char quantized = static_cast<char>(coeff);
    out[idx] = quantized;  // WAW race: multiple threads write to the same address 'out[idx]'
}
