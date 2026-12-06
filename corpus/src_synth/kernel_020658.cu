// task: Build a grid for embedding potentials in QM/MM calculations, int indices.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N - number of points
// bounds: N > 0
// launch: (N + blockDim.x - 1) / blockDim.x threads per block

__device__ void calculate_potential(int* grid, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Example potential calculation: distance-based
    for (int i = 0; i <= N; ++i) {  // Out-of-bounds write here
        long long dist = abs(idx - i);
        grid[idx] += dist * dist;  // Writing one past the allocated range
    }
}

extern "C" __global__ void kernel_entry(int* grid, int N) {
    calculate_potential(grid, N);
}
