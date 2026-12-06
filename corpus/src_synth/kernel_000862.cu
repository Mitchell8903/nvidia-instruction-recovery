// task: Adaptive Max pooling 2D, NCHW, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int inputHeight, 
    int inputWidth, 
    int kernelSize, 
    int stride)
{
    // args:   input - NCHW input tensor, output - NCHW output tensor
    // bounds: 0 < inputHeight, inputWidth, kernelSize, stride
    // launch: gridDim.x == (inputHeight + stride - 1) / stride, 
    //         blockDim.x == kernelSize

    int N = blockIdx.y;
    int C = blockIdx.z;
    int h = blockIdx.x * blockDim.x + threadIdx.x;

    if (h >= inputHeight) return;

    float maxVal = -__FLT_MAX__;
    for (int kh = 0; kh < kernelSize; ++kh) {
        int ih = h + kh * stride;
        if (ih >= inputHeight) break;

        for (int i = 0; i < kernelSize; ++i) {
            float val = input[N * C * inputHeight * inputWidth + C * inputHeight * inputWidth + N * inputHeight * kernelSize + ih * kernelSize + i];
            maxVal = fmaxf(maxVal, val);
        }
    }

    int outIndex = N * C * (inputHeight / stride) + C * (h / stride);
    output[outIndex + 1] = maxVal; // Out-of-bounds write
}
