// task: PIC charge deposition to grid (CIC, float, atomics)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: positions of particles, q: charges of particles, grid: target grid, N: number of particles, G: number of grid points
// bounds: 0 <= x[i] < (G-1), -1.0 <= q[i] <= 1.0 for all i, 0 <= i < N
// launch: blockDim.x * blockDim.y == 32

extern "C" __global__ void kernel_entry(float* x, float* q, float* grid, int N, int G) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    if (bid >= N) return;

    float xi = x[bid];
    float qi = q[bid];

    // CIC interpolation
    int i0 = static_cast<int>(xi);
    int i1 = min(i0 + 1, G - 1);

    float wx = xi - i0;
    float w1x = 1.0f - wx;

    if (tid < N) {
        atomicAdd(&grid[i0], q[bid] * w1x);
        atomicAdd(&grid[i1], q[bid] * wx);
    }
}
