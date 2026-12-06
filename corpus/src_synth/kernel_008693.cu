// task: Frame blending (additive, float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int width, int height) {
    // args:   output - output buffer for blended result, input1 - first input image, input2 - second input image, width - width of the images, height - height of the images
    // bounds: input1 and input2 must be at least as large as width * height elements, output must have at least width * height elements
    // launch: grid-stride loop over the pixels

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < width * height; i += stride) {
        output[i] = input1[i] + input2[i];
    }
}
