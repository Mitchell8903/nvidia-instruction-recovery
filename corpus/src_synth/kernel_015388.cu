// task: Compute `double` Alfven speed on a grid.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   bx (block size x), by (block size y)
// bounds: grid_size_x * grid_size_y <= 2147483647
// launch: grid_size_x and grid_size_y must be positive

extern "C" __global__ void kernel_entry(double* Bx, double* By, double* Bz, double* gamma, double* Alfven_speed, int grid_size_x, int grid_size_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size_x || idy >= grid_size_y) {
        return;
    }

    long long index = static_cast<long long>(idy) * grid_size_x + idx;

    double Bx_val = Bx[index];
    double By_val = By[index];
    double Bz_val = Bz[index];
    double gamma_val = gamma[index];

    double Alfven_speed_val = (Bx_val * Bx_val + By_val * By_val + Bz_val * Bz_val) / (gamma_val * (Bx_val * Bx_val + By_val * By_val));

    // Inject WAW race by removing the atomic protection
    Alfven_speed[index] = Alfven_speed_val;
}
