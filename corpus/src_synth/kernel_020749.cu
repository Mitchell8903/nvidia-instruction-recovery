// task: Image resizing using bilinear interpolation
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input, char* output,
    int inputWidth, int inputHeight, int outputWidth, int outputHeight) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outputWidth || y >= outputHeight) return;

    const float srcX = static_cast<float>(x) / (outputWidth - 1) * (inputWidth - 1);
    const float srcY = static_cast<float>(y) / (outputHeight - 1) * (inputHeight - 1);

    const int x0 = static_cast<int>(srcX);
    const int y0 = static_cast<int>(srcY);
    const int x1 = min(x0 + 1, inputWidth); // Change from inputWidth - 1 to inputWidth
    const int y1 = min(y0 + 1, inputHeight - 1);

    const float u = srcX - x0;
    const float v = srcY - y0;

    const float p00 = input[y0 * inputWidth + x0];
    const float p01 = input[y1 * inputWidth + x0];
    const float p10 = input[y0 * inputWidth + x1]; // Potential out-of-bounds read
    const float p11 = input[y1 * inputWidth + x1];

    const float q0 = (1 - u) * p00 + u * p10;
    const float q1 = (1 - u) * p01 + u * p11;

    output[y * outputWidth + x] = static_cast<char>((1 - v) * q0 + v * q1);
}
