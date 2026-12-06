// task: FDM explicit scheme for Black-Scholes PDE, storing boundary conditions in constant memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_prices: output array of prices, shape [nx, ny]
//         nx: number of x points (width), must be > 0
//         ny: number of y points (height), must be > 0
//         dt: time step, must be > 0
//         dx: spatial step in x direction, must be > 0
//         dy: spatial step in y direction, must be > 0
// bounds: nx, ny > 0, dt, dx, dy > 0
// launch: gridDim.x * blockDim.x == nx, gridDim.y * blockDim.y == ny
extern "C" __global__ void kernel_entry(float* d_prices, int nx, int ny, float dt, float dx, float dy) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny) {
        float price = d_prices[y * nx + x];
        float derivative_x = (d_prices[y * nx + (x + 1)] - d_prices[y * nx + (x - 1)]) / (2 * dx);
        float derivative_y = (d_prices[(y + 1) * nx + x] - d_prices[(y - 1) * nx + x]) / (2 * dy);

        // Explicit FDM update
        float new_price = price + dt * (-0.5f * (derivative_x * derivative_x + derivative_y * derivative_y));

        d_prices[y * nx + x] = new_price;
    }
}
