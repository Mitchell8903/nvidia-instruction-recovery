// task: Propagate 2D Majority Rule CA next state for `int8` cells with Moore neighborhood and reflective boundaries, using pre-computed neighbor indices.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t *cell, int8_t *next_cell, const int8_t *neighbors, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    long long x = idx % width;
    long long y = idx / width;

    // Reflective boundaries
    int8_t val = cell[idx];
    int8_t count[2] = {0, 0}; // [0] for val-1, [1] for val+1

    // Count occurrences of val-1 and val+1 in the neighborhood
    for (int i = 0; i < 8; ++i) {
        long long nx = x + neighbors[i * 2];
        long long ny = y + neighbors[i * 2 + 1];
        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
            int8_t nval = cell[ny * width + nx];
            count[nval == val - 1]++;
            count[nval == val + 1]++;
        }
    }

    // Propagate the majority rule
    next_cell[idx] = (count[1] > count[0]) ? val + 1 : ((count[0] > count[1]) ? val - 1 : val);
}
