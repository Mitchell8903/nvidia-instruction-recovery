// task: Simulate phase separation using a conserved order parameter (float, Cahn-Hilliard equation explicit step)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   op: current order parameter field, d_op: Laplacian of op, dt: time step
// bounds: 2D grid with boundary conditions handled by caller
// launch: grid and block size must be chosen such that (gridDim.x * blockDim.x) * (gridDim.y * blockDim.y) >= width * height

extern "C" __global__ void kernel_entry(float* op, float* d_op, float dt, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;

        // Compute Laplacian at current point
        float laplacian = 0.0f;
        if (x > 0)     laplacian += op[idx - 1];
        if (x < width-1)laplacian -= op[idx - 1];
        if (y > 0)     laplacian += op[idx - width];
        if (y < height-1)laplacian -= op[idx - width];

        // Update order parameter using explicit Cahn-Hilliard equation
        op[idx] = dt * d_op[idx] * laplacian; // Removed atomicAdd to introduce WAW race
    }
}
