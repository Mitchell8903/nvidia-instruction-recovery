// task: Compute intra prediction mode 7 (diagonal up-left, 8x8 block)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input image, out: output image, w: width, h: height
// bounds: 0 <= x < w, 0 <= y < h
// launch: at least 8x8 blocks, with grid stride

extern "C" __global__ void kernel_entry(char* in, char* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        // Compute intra prediction mode 7
        if (x > 0 && y > 0) {
            out[y * w + x] = in[(y - 1) * w + x - 1]; // Removed atomicAdd, replaced with plain write
        } else {
            out[y * w + x] = 128; // Default value if on boundary
        }
    }
}
