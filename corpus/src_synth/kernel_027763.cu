// task: Chroma 4:2:2 subsampling (vertical average, uint8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input:  input data in YCbCr 4:2:2 format, width: width of the image, height: height of the image
// bounds: width and height must be positive integers
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height / 2) return;

    const long long idxY = y * width + x;
    const long long idxCbCr = ((long long)y >> 1) * (width >> 1) + (x >> 1);

    output[idxY] = input[idxY];
    output[idxY + width * height + 1] = (input[idxCbCr] + input[idxCbCr + width / 2]) / 2; // oob_write
}
