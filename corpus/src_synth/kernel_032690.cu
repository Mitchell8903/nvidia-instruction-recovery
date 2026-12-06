// task: Tissue growth simulation (float, cellular automata, 3D)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prev_grid: input grid of floats representing previous tissue state
// bounds: 3D grid with dimensions X, Y, Z, where X*Y*Z <= MAX_ELEMENTS
// launch: Launch with gridDim = { ceil(X/THREADS_X), ceil(Y/THREADS_Y), ceil(Z/THREADS_Z) }, 
//          blockDim = { THREADS_X, THREADS_Y, THREADS_Z }

extern "C" __global__ void kernel_entry(float* prev_grid, float* output_grid, int X, int Y, int Z) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= X || idy >= Y || idz >= Z) return;

    long long index = ((long long)idz * Y + idy) * X + idx;
    float current_value = prev_grid[index];

    // Cellular automata logic: Example rule - cell grows if more than half of its neighbors are alive
    float sum_neighbors = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx = idx + dx, ny = idy + dy, nz = idz + dz;
                if (nx < 0 || nx >= X || ny < 0 || ny >= Y || nz < 0 || nz >= Z) continue;
                sum_neighbors += prev_grid[((long long)nz * Y + ny) * X + nx];
            }
        }
    }

    float new_value = current_value + (sum_neighbors > X * Y * Z / 8.0f ? 1.0f : -1.0f);

    // Clamp values between 0 and 1
    output_grid[index] = new_value;  // Injected: removed atomic operation and serialisation check
}
