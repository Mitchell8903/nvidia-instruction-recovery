// task: Evaluate basis functions for B-spline patches across a grid (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coords: 2D grid coordinates in [0, n-1] x [0, m-1]
// bounds: n > 0, m > 0
// launch: 1D grid of (n * m) blocks, 1 thread per block
extern "C" __global__ void kernel_entry(float* basis_values, const float* coords, int n, int m, int degree) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * m) return;

    int x = idx % n;
    int y = idx / n;

    // Evaluate B-spline basis functions
    for (int i = 0; i <= degree; ++i) {
        for (int j = 0; j <= degree; ++j) {
            float u = coords[idx * 2];
            float v = coords[idx * 2 + 1];

            // Compute B-spline basis functions using de Boor's algorithm
            // Simplified version assuming linear basis functions
            if (i == x && j == y) {
                basis_values[idx * (degree + 1) + j] = 1.0f;
            } else {
                basis_values[(idx * (degree + 1)) + j + 1] = 0.0f; // Out-of-bounds write
            }
        }
    }
}
