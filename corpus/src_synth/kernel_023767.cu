// task: 3D FDM with cooperative groups for global synchronization points (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: input 3D array, shape [nx, ny, nz], dtype: float
// bounds: nx > 0, ny > 0, nz > 0
// launch: (1, 1, 1) with grid and block sizes determined externally

extern "C" __global__ void kernel_entry(float* u, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) {
        return;
    }

    __shared__ float sh_u[4][4][4];

    int ix = threadIdx.x + 1;
    int iy = threadIdx.y + 1;
    int iz = threadIdx.z + 1;

    if (ix < 3 && iy < 3 && iz < 3) {
        sh_u[ix][iy][iz] = u[idz * nx * ny + idy * nx + idx];
    }

    __syncthreads();

    if (ix > 0 && ix < 2 && iy > 0 && iy < 2 && iz > 0 && iz < 2) {
        // Perform FDM update using shared memory
        float new_value = (sh_u[ix-1][iy-1][iz-1] + sh_u[ix+1][iy-1][iz-1] +
                           sh_u[ix-1][iy+1][iz-1] + sh_u[ix+1][iy+1][iz-1] +
                           sh_u[ix-1][iy-1][iz+1] + sh_u[ix+1][iy-1][iz+1] +
                           sh_u[ix-1][iy+1][iz+1] + sh_u[ix+1][iy+1][iz+1]) / 8.0f;
        u[idz * nx * ny + idy * nx + idx] = new_value;
    }
}
