// task: Multigrid smoother with Red-Black Gauss-Seidel for even points (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* grid, float* rhs, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Red-Black Gauss-Seidel for even points
    if ((x + y) % 2 == 0) {
        float laplacian = (
            grid[(y - 1) * width + x] +
            grid[(y + 1) * width + x] +
            grid[y * width + (x - 1)] +
            grid[y * width + (x + 1)] -
            4.0f * grid[y * width + x]
        ) / 4.0f;
        float new_value = grid[y * width + x] - ((grid[y * width + x] - rhs[y * width + x]) / laplacian);
        if (new_value < 0.0f) {
            new_value = 0.0f;
        }
        grid[y * width + x] = new_value;
    }

    __syncthreads();
}
