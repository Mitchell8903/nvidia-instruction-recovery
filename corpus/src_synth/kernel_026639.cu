// task: Calculate horizontal differences for 17x16 uint8_t image, then binarize for dHash
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img (input image data), output (output difference data)
// bounds: width = 17, height = 16
// launch: grid-stride loop over rows, block size of 1 thread per row

extern "C" __global__ void kernel_entry(const unsigned char* __restrict__ img, unsigned char* __restrict__ output) {
    const int width = 17;
    const int height = 16;

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;

    for (int col = 0; col < width - 1; ++col) {
        output[row * width + col] = img[(row * width + col)] > img[(row * width + col + 1)];
        // Removed __syncthreads() to introduce WAR data race
    }
}
