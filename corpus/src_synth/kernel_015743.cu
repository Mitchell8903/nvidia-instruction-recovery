// task: Apply `double` periodic boundary conditions for a 3D spectral method.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: double* - input/output array of length nx*ny*nz
// bounds: 0 <= x, y, z < nx, ny, nz
// launch: nx * ny * nz threads

extern "C" __global__ void kernel_entry(double* data, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    double x = idx % nx;
    double y = (idx / nx) % ny;
    double z = (idx / (nx * ny)) % nz;

    // Apply periodic boundary conditions
    data[idx] = sin(x);  // Removed atomicity and serialisation
}
