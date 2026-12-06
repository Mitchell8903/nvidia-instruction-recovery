// task: FDTD 3D Ez update for non-uniform grid (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   Ez_in: input electric field E_z at time t, float*
//         Ez_out: output electric field E_z at time t+1, float*
//         Ex_in: input electric field E_x at time t, float*
//         Ey_in: input electric field E_y at time t, float*
//         h2: squared half cell size, float
//         dx: grid spacing in x direction, float
//         dy: grid spacing in y direction, float
//         dz: grid spacing in z direction, float
//         nx: number of cells in x direction, int
//         ny: number of cells in y direction, int
//         nz: number of cells in z direction, int
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nz+255)/256, (ny+31)/32, (nx+31)/32

__device__ float computeEx(float Ez, float Ey, float h2) {
    return (Ey - Ez) / h2;
}

__device__ float computeEy(float Ez, float Ex, float h2) {
    return -(Ex + Ez) / h2;
}

extern "C" __global__ void kernel_entry(
    float* Ez_in, float* Ez_out,
    float* Ex_in, float* Ey_in,
    float h2, float dx, float dy, float dz,
    int nx, int ny, int nz
) {
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (k >= nz || j >= ny || i >= nx) return;

    float Ez_up = Ez_in[(k+1) * nx * ny + j * nx + i];
    float Ey_up = Ey_in[(k+1) * nx * ny + j * nx + i];

    // Introduce barrier divergence
    if (i < nx - 1) {
        __syncthreads();
    }

    Ez_out[k * nx * ny + j * nx + i] =
        computeEx(Ez_up, Ey_up, h2);
}
