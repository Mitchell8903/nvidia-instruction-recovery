// task: Fused 2D Forward LeGall 5/3 Wavelet Transform and scalar quantization (int to short)
// injection_type: oob_write

// args:   in: input image as char array; out: output image as short array; width: width of the image; height: height of the image
// bounds: 0 <= x < width, 0 <= y < height
// launch: width * height threads

#include <cuda_runtime.h>

__device__ float quantize(float value) {
    return static_cast<short>(value);
}

extern "C" __global__ void kernel_entry(char* in, short* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform forward LeGall 5/3 wavelet transform
    float h0 = in[y * width + x];
    float h1 = in[(y + 1) * width + x];
    float v0 = in[y * width + (x + 1)];
    float d0 = in[(y + 1) * width + (x + 1)];

    float a = h0 + v0;
    float b = h0 - v0;
    float c = h1 + d0;
    float d = h1 - d0;

    // Quantize the results
    out[y * width + x] = quantize(a);
    out[(y + 1) * width + x] = quantize(b);
    out[y * width + (x + 1)] = quantize(c); // Out-of-bounds write here
    out[(y + 1) * width + (x + 2)] = quantize(d); // Out-of-bounds write here
}
