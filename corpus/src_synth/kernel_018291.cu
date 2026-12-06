// task: Compute LBP 5x5 pattern (uint8, with circular sampling)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid-stride loop, block size should be at least 32x32

extern "C" __global__ void kernel_entry(const unsigned char* __restrict__ in, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    unsigned char lbp_value = 0;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            if (i == 0 && j == 0) continue;
            const int idx = x + i * width + y + j; // Change to allow out-of-bounds access
            lbp_value <<= 1;
            lbp_value |= (in[idx] > in[y * width + x]);
        }
    }

    // Assuming the output is to be written back to global memory
    // This example only computes the LBP value and does not write it anywhere.
}
