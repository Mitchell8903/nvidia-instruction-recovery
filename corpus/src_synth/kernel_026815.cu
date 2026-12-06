// task: Fused wHash for single 1920x1080 float image: resize to 32x32, Daubechies D4, extract LL, variance, binarize, pack
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* input, int widthIn, int heightIn, float* output, int widthOut, int heightOut
// bounds: widthIn * heightIn > 0, widthOut * heightOut > 0, widthOut <= widthIn / 4, heightOut <= heightIn / 4
// launch: 32x32 threads per block

extern "C" __global__ void kernel_entry(float* input, int widthIn, int heightIn, float* output, int widthOut, int heightOut) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= widthOut || y >= heightOut) return;

    float acc = 0.0f;

    for (int i = y * 4; i < (y + 1) * 4 && i < heightIn; ++i) {
        for (int j = x * 4; j < (x + 1) * 4 && j < widthIn; ++j) {
            acc += input[i * widthIn + j];
        }
    }

    const float avg = acc / 16.0f;
    output[y * widthOut + x] = avg * avg;
}
