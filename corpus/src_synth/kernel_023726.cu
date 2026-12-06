// task: PIC particle-mesh interpolation using trilinear weights (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   output: double* - output data points
// bounds: grid_size: int - size of the 3D grid
// launch: grid_size * grid_size * grid_size threads per block, 1 block

extern "C" __global__ void kernel_entry(double* output, const double* input_data, int grid_size) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= static_cast<long long>(grid_size * grid_size * grid_size)) return;

    int x = static_cast<int>(idx % grid_size);
    int y = static_cast<int>((idx / grid_size) % grid_size);
    int z = static_cast<int>(idx / (grid_size * grid_size));

    double dx = idx - (x + y * grid_size + z * grid_size * grid_size);
    double dy = (x + y * grid_size + z * grid_size * grid_size) - (x + y * grid_size + z * grid_size * grid_size);
    double dz = (y + z * grid_size * grid_size) - (y + z * grid_size * grid_size);

    int x0 = max(0, min(grid_size - 1, x));
    int x1 = max(0, min(grid_size - 1, x + 1));
    int y0 = max(0, min(grid_size - 1, y));
    int y1 = max(0, min(grid_size - 1, y + 1));
    int z0 = max(0, min(grid_size - 1, z));
    int z1 = max(0, min(grid_size - 1, z + 1));

    double wx0 = (x1 - x) / (x1 - x0);
    double wx1 = (x - x0) / (x1 - x0);
    double wy0 = (y1 - y) / (y1 - y0);
    double wy1 = (y - y0) / (y1 - y0);
    double wz0 = (z1 - z) / (z1 - z0);
    double wz1 = (z - z0) / (z1 - z0);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[idx] = (
        input_data[(x0 + y0 * grid_size + z0 * grid_size * grid_size)] * wx0 * wy0 * wz0 +
        input_data[(x1 + y0 * grid_size + z0 * grid_size * grid_size)] * wx1 * wy0 * wz0 +
        input_data[(x0 + y1 * grid_size + z0 * grid_size * grid_size)] * wx0 * wy1 * wz0 +
        input_data[(x1 + y1 * grid_size + z0 * grid_size * grid_size)] * wx1 * wy1 * wz0 +
        input_data[(x0 + y0 * grid_size + z1 * grid_size * grid_size)] * wx0 * wy0 * wz1 +
        input_data[(x1 + y0 * grid_size + z1 * grid_size * grid_size)] * wx1 * wy0 * wz1 +
        input_data[(x0 + y1 * grid_size + z1 * grid_size * grid_size)] * wx0 * wy1 * wz1 +
        input_data[(x1 + y1 * grid_size + z1 * grid_size * grid_size)] * wx1 * wy1 * wz1
    );
}
