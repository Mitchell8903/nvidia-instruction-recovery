// task: 2D FDM with ghost cell update for periodic boundary conditions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input grid, out: output grid, nx: width of grid, ny: height of grid, dx: grid spacing in x direction, dy: grid spacing in y direction
// bounds: nx > 0, ny > 0, dx > 0.0f, dy > 0.0f
// launch: (nx + 2) * (ny + 2), 1

__device__ float calculate_next_value(float* in, int x, int y, int nx, int ny) {
    long long idx = static_cast<long long>(y) * (nx + 4) + x;
    return (
        in[idx - (nx + 4)] +
        in[idx - 1] +
        in[idx] +
        in[idx + 1] +
        in[idx + (nx + 5)] // out-of-bounds read
    ) / 5.0f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= 0 && x < nx && y >= 0 && y < ny) {
        out[y * (nx + 2) + x] = calculate_next_value(in, x, y, nx, ny);
    }
}
