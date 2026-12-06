// task: Bilinear interpolation for resizing 1D feature maps, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input feature map, output: output feature map, widthIn: input width, heightIn: input height, widthOut: output width, heightOut: output height
// bounds: widthIn, heightIn, widthOut, heightOut are positive integers
// launch: 1D grid with block size of (1)

extern "C" __global__ void kernel_entry(float* input, float* output, int widthIn, int heightIn, int widthOut, int heightOut) {
    int x = blockIdx.x;
    if (x >= widthOut) return;

    for (int y = 0; y < heightOut; ++y) {
        float x1 = (float)x * (widthIn - 1.0f) / (widthOut - 1.0f);
        int xi1 = (int)x1;
        int xi2 = min(xi1 + 1, widthIn); // Out of bounds write here

        float y1 = (float)y * (heightIn - 1.0f) / (heightOut - 1.0f);
        int yi1 = (int)y1;
        int yi2 = min(yi1 + 1, heightIn);

        float dx = x1 - xi1;
        float dy = y1 - yi1;

        output[y * widthOut + x] = 
            (1.0f - dx) * ((1.0f - dy) * input[(yi1 * widthIn + xi1)] +
                         dy * input[(yi2 * widthIn + xi1)]) +
            dx * ((1.0f - dy) * input[(yi1 * widthIn + xi2)] +
                  dy * input[(yi2 * widthIn + xi2)]);
    }
}
