// task: 3D explicit 7-point stencil with constant coefficients (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data - input data grid, out_data - output data grid
// bounds: in_data and out_data must be at least 3 elements wide, high, and deep
// launch: grid-dim.x >= 1, block-dim.x >= 1; grid-dim.y >= 1, block-dim.y >= 1; grid-dim.z >= 1, block-dim.z >= 1

extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int width, int height, int depth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= width || idy >= height || idz >= depth) {
        return;
    }

    double sum = 0.0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                long long x = idx + dx;
                long long y = idy + dy;
                long long z = idz + dz;

                if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < depth) {
                    sum += in_data[z * width * height + y * width + x];
                }
            }
        }
    }

    out_data[idz * width * height + idy * width + idx] = sum; // WAW data race here
}
