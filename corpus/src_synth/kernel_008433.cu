// task: Binary image closing 3x3 (dilation then erosion) `uint8` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input binary image, dst: output binary image, w: width, h: height
// bounds: src and dst are of size w x h, all values in [0, 1]
// launch: any positive grid/block size
extern "C" __global__ void kernel_entry(const unsigned char* src, unsigned char* dst, int w, int h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= w || idy >= h) return;

    const int center_idx = idy * w + idx;

    __shared__ unsigned char shared[3][3];
    int shx = threadIdx.x - 1;
    int shy = threadIdx.y - 1;

    // Load the neighborhood into shared memory
    if (shx >= 0 && shx < 3 && shy >= 0 && shy < 3) {
        shared[shy + 1][shx + 1] = src[center_idx + shx + w * shy];
    }
    __syncthreads();

    // Dilation
    unsigned char dilated = 0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            dilated |= shared[y + 1][x + 1];
        }
    }

    // Erosion
    unsigned char eroded = 1;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            eroded &= shared[y + 1][x + 1];
        }
    }

    // Introduce out-of-bounds write
    dst[center_idx + 1] = eroded; // Out of bounds write here
}
