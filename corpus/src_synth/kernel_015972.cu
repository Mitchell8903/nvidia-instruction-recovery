// task: Compute 3D vorticity components from wind field using centered differences (double).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double safeAccess(double* arr, long long idx, int dim, int pad) {
    if (idx >= 0 && idx < dim + 2 * pad)
        return arr[idx];
    else
        return arr[idx % dim]; // periodic boundary conditions
}

extern "C" __global__ void kernel_entry(double* u, double* v, double* w, double* wx, double* wy, double* wz,
                                       int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz)
        return;

    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    long long pad = 1; // padding for centered differences

    wx[idx] = safeAccess(u, idx + nx, nx, pad) - safeAccess(u, idx, nx, pad); // OOB READ here
    wy[idx] = safeAccess(v, idx + nx, ny, pad) - safeAccess(v, idx, ny, pad);
    wz[idx] = safeAccess(w, idx + nz, nz, pad) - safeAccess(w, idx, nz, pad);

    __syncthreads();
}
