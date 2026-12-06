// task: Determine `double` ocean vertical salinity flux from mixing.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* __restrict__ s, double* __restrict__ h, double* __restrict__ f, int nx, int nz
// bounds: 0 <= x < nx, 0 <= z < nz
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(double* __restrict__ s, double* __restrict__ h, double* __restrict__ f, int nx, int nz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= nx) return;

    for (int z = 0; z < nz; ++z) { // Change nz-1 to nz
        const double s_xz = s[x * nz + z];
        const double s_xz1 = s[x * nz + z + 1]; // Change z+1 to z+2
        const double h_z = h[z];
        const double h_z1 = h[z + 1];
        f[x * (nz - 1) + z] = (s_xz1 - s_xz) / (h_z1 - h_z);
    }
}
