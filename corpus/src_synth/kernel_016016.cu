// task: Calculate 3D pressure perturbation from base state (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_baseState: double* - Base state pressure field.
//         d_perturbation: double* - Pressure perturbation field to be computed.
//         d_x: int* - X coordinates of points in the grid.
//         d_y: int* - Y coordinates of points in the grid.
//         d_z: int* - Z coordinates of points in the grid.
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: (nx+blockSize-1)/blockSize, (ny+blockSize-1)/blockSize, (nz+blockSize-1)/blockSize

__device__ double calculatePerturbation(double baseState, double perturbation, double x, double y, double z) {
    // Example operation: compute pressure perturbation as a function of coordinates and base state
    return baseState * sin(x + y + z);
}

extern "C" __global__ void kernel_entry(const double* d_baseState, double* d_perturbation, const int* d_x, const int* d_y, const int* d_z, int nx, int ny, int nz) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                    (blockIdx.y * blockDim.y + threadIdx.y) * nx +
                    (blockIdx.z * blockDim.z + threadIdx.z) * nx * ny;
    
    if (idx >= nx * ny * nz) return;

    double x = static_cast<double>(d_x[idx]);
    double y = static_cast<double>(d_y[idx]);
    double z = static_cast<double>(d_z[idx]);

    d_perturbation[idx + 1] = calculatePerturbation(d_baseState[idx], 0.0, x, y, z); // Out-of-bounds write
}
