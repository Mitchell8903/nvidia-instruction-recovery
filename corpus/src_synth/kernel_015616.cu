// task: Calculate `double` ocean mixed layer turbulent kinetic energy.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_u: input velocity in u-direction, d_v: input velocity in v-direction, d_w: input velocity in w-direction,
//         d_tke: output turbulent kinetic energy array
// bounds: grid size is (nx, ny, nz), d_u, d_v, d_w, and d_tke are 3D arrays of dimensions (nz, ny, nx)
// launch: (gridSizeX, gridSizeY, gridSizeZ) = ((nx + blockDim.x - 1) / blockDim.x, (ny + blockDim.y - 1) / blockDim.y, (nz + blockDim.z - 1) / blockDim.z),
//         (blockDimX, blockDimY, blockDimZ) = (32, 8, 8)

extern "C" __global__ void kernel_entry(double* d_u, double* d_v, double* d_w, double* d_tke, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    double u = d_u[z * ny * nx + y * nx + x];
    double v = d_v[z * ny * nx + y * nx + x];
    double w = d_w[z * ny * nx + y * nx + x];

    __syncthreads(); // Removed to introduce race

    double tke = 0.5 * (u * u + v * v + w * w);

    d_tke[z * ny * nx + y * nx + x] = tke;
}
