// task: Sample Adaptive Offset (SAO) edge offset (Y plane, uint8)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, strideIn: pitch of input image, strideOut: pitch of output image
// bounds: width > 0, height > 0, strideIn >= width, strideOut >= width
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(const unsigned char* in, unsigned char* out, int width, int height, int strideIn, int strideOut) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = 0; y < height; ++y) {
        const int idxIn = y * strideIn + x;
        const int idxOut = y * strideOut + x;

        unsigned char left = (x > 0) ? in[idxIn - 1] : in[idxIn]; // No change
        unsigned char right = (x < width - 1) ? in[idxIn + 2] : in[idxIn]; // Shifted read index by +1

        out[idxOut] = static_cast<unsigned char>((left + right) / 2);
    }
}
