// task: FDTD 3D pressure update using atomic operations for boundary conditions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* p_new : Output array to store updated pressures
//         float* p_old : Input array with old pressures
//         float* f     : Force array for updates
//         int    nx     : Number of grid points in x direction
//         int    ny     : Number of grid points in y direction
//         int    nz     : Number of grid points in z direction
// bounds: nx > 0, ny > 0, nz > 0
// launch: (nx+32-1)/32 * (ny+32-1)/32 * (nz+32-1)/32 blocks with 32 threads per block

__device__ __forceinline__
float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* p_new, float* p_old, float* f, int nx, int ny, int nz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 3 && x < nx-2 && y >= 3 && y < ny-2 && z >= 3 && z < nz-2) {
        float new_p = p_old[x + (y+1)*nx + (z+1)*nx*ny] +
                      p_old[x - 1 + y*nx + (z+1)*nx*ny] +
                      p_old[x + (y-1)*nx + (z+1)*nx*ny] +
                      p_old[x + (y+1)*nx + z*nx*ny] +
                      p_old[x - 1 + y*nx + z*nx*ny] +
                      p_old[x + (y-1)*nx + z*nx*ny] -
                      f[x + y*nx + z*nx*ny];
        new_p = clamp(new_p, 0.0f, 1000.0f);
        atomicAdd(&p_new[x + (y+1)*nx + (z+1)*nx*ny], new_p); // OOB write here
    }
}
