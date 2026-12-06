// task: JPEG2000 Bit-plane coding for wavelet coefficients (simplified, single MSB plane, int to bitstream)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input:  Input image data as a flattened array of integers
//        output: Output bitstream data as a flattened array of bits
// bounds: input and output arrays are large enough to hold all data
// launch: Launch with gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = height, blockDim.x = 256, blockDim.y = 1

__device__ void setBit(unsigned char *output, int index, int bit) {
    output[index >> 3] |= (bit << (index & 7));
}

extern "C" __global__ void kernel_entry(const int *input, unsigned char *output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y;

    if (x < width && y < height) {
        int index = y * width + x;
        int value = input[index];
        for (int bit = 0; bit <= sizeof(value) * 8; ++bit) { // Change '<' to '<='
            setBit(output, index * sizeof(value) * 8 + bit, (value >> bit) & 1);
        }
    }
}
