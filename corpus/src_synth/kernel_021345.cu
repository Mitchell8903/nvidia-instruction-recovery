// task: Initialize float pheromone matrix with inverse distances
// injection_type: safe

#include <cuda_runtime.h>

// args:   n: size of the matrix, src: source index, dst: destination index, pos: positions array, pheromones: pheromone matrix
// bounds: n > 0, src and dst are valid indices for pos, pos contains unique coordinates within bounds of a grid
// launch: 1 block per row, each thread calculates one element in the corresponding row

extern "C" __global__ void kernel_entry(int n, int src, int dst, float* pos, float* pheromones) {
    const int row = blockIdx.x;
    if (row >= n) return;

    const float x1 = pos[src * 2];
    const float y1 = pos[src * 2 + 1];
    const float x2 = pos[dst * 2];
    const float y2 = pos[dst * 2 + 1];

    const float dx = x2 - x1;
    const float dy = y2 - y1;
    const float distance = sqrtf(dx * dx + dy * dy);

    if (distance == 0.0f) {
        pheromones[row * n + dst] = 0.0f; // Avoid division by zero
    } else {
        pheromones[row * n + dst] = 1.0f / distance;
    }
}
