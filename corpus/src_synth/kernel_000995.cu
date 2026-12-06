// task: Pad 2D tensor with reflection padding, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input tensor, output: output tensor, padWidth: padding widths (top/bottom, left/right), inHeight: input height, inWidth: input width, outHeight: output height, outWidth: output width
// bounds: input and output tensors have sufficient size for the given dimensions and padding
// launch: grid stride loop over output tensor elements
extern "C" __global__ void kernel_entry(float* input, float* output, int padWidthTop, int padWidthBottom, int padWidthLeft, int padWidthRight, int inHeight, int inWidth, int outHeight, int outWidth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outWidth || y >= outHeight) return;

    int i = x - padWidthLeft;
    int j = y - padWidthTop;

    if (i < 0) {
        i = -i; // Reflect across the left edge
    } else if (i >= inWidth) {
        i = 2 * inWidth - i - 2; // Reflect across the right edge
    }

    if (j < 0) {
        j = -j; // Reflect across the top edge
    } else if (j >= inHeight) {
        j = 2 * inHeight - j - 2; // Reflect across the bottom edge
    }

    output[y * outWidth + x] = input[j * inWidth + i];
}
