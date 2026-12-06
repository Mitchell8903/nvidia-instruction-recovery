// task: FDTD 2D update using a subgrid method for fine features (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridWidth(int), gridHeight(int), dt(float), dx(float), dy(float)
// bounds: gridWidth > 0, gridHeight > 0, dt >= 0, dx > 0, dy > 0
// launch: (gridWidth+16)/16 * (gridHeight+16)/16, 1

extern "C" __global__ void kernel_entry(int* u, int* unew, int gridWidth, int gridHeight, float dt, float dx, float dy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridWidth && y < gridHeight) {
        const int idx = y * gridWidth + x;
        float laplacian = 0.0f;

        // Compute Laplacian using subgrid method
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (x + i >= 0 && x + i < gridWidth && y + j >= 0 && y + j < gridHeight) {
                    laplacian += u[(y + j) * gridWidth + (x + i)];
                }
            }
        }

        // Update using FDTD formula
        unew[idx] = u[idx] - dt * laplacian / (dx * dy);
    } else {
        const int outOfBoundsIdx = y * gridWidth + x;
        unew[outOfBoundsIdx + 1] = u[outOfBoundsIdx]; // Out-of-bounds write
    }
}
