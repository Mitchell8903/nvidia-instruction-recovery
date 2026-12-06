// task: Frame differencing absolute (abs(I1-I2), uint8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   I1: input image 1, I2: input image 2, output: difference, width: image width, height: image height
// bounds: I1 and I2 must be aligned, width and height must be multiples of block size
// launch: grid size (height / blockDim.y, width / blockDim.x), block size (blockDim.y, blockDim.x)

extern "C" __global__ void kernel_entry(const unsigned char* I1, const unsigned char* I2, unsigned char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        const unsigned char diff = abs(I1[idx] - I2[idx]);
        output[idx + 1] = diff; // Injected out-of-bounds write
    }
}
