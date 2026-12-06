// task: Distance transform (initial pass, Manhattan distance) `int` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input array of ints, output: output array of ints, width: grid width, height: grid height
// bounds: 0 <= x < width, 0 <= y < height
// launch: dynamic (grid and block sizes can vary)

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    int min_distance = abs(input[y * width + x]);

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = x + dx;
            const int ny = y + dy;

            // Out-of-bounds read vulnerability
            min_distance = min(min_distance, abs(input[ny * width + nx + 1]));
        }
    }

    output[y * width + x] = min_distance;
}
