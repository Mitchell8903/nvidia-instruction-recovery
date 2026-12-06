// task: Fused JPEG2000 2D Forward LeGall 5/3 Wavelet Transform and scalar quantization (int to short, one level)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const short* input, 
    int width, 
    int height, 
    short* output) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform LeGall 5/3 Wavelet Transform
    short LL = input[y * width + x];
    short HL = (input[(y + 1) * width + x] - LL) >> 2;
    short LH = (input[y * width + x + 1] - LL) >> 2;
    short HH = (input[(y + 1) * width + x + 1] - HL - LH - LL) >> 2;

    // Perform scalar quantization
    short qLL = (LL + 32) / 64;
    short qHL = (HL + 32) / 64;
    short qLH = (LH + 32) / 64;
    short qHH = (HH + 32) / 64;

    // Store the output
    output[y * width + x + 1] = qLL; // Out-of-bounds write
}
