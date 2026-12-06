// task: Perform a flux-difference splitting calculation (e.g., for Euler, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   U: input state vectors of size 4 * nx * ny * nz (double)
// bounds: U is assumed to be properly allocated and initialized
// launch: gridDim.x = nx, gridDim.y = ny, gridDim.z = nz; blockDim.x = blockDim.y = blockDim.z = 1

__device__ double flux(double u0, double u1) {
    return (u0 + u1) / 2.0;
}

extern "C" __global__ void kernel_entry(const double* U, double* F, int nx, int ny, int nz) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    long long iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix < nx && iy < ny && iz < nz) {
        long long idx = iz * nx * ny + iy * nx + ix;

        F[idx] = flux(U[idx], U[idx + 1]); // OOB read here
    }
}
