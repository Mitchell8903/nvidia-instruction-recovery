// task: Update grid-based electric potential using successive over-relaxation (SOR) (float, 3D 7-point stencil)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u_new - output, float* of shape (nx, ny, nz)
// bounds: nx > 0, ny > 0, nz > 0
// launch: gridDim.x * blockDim.x == nx, gridDim.y * blockDim.y == ny, gridDim.z * blockDim.z == nz

extern "C" __global__ void kernel_entry(float* u_new, const float* u_old, float omega) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= 1 && ix < gridDim.x - 1 && iy >= 1 && iy < gridDim.y - 1 && iz >= 1 && iz < gridDim.z - 1) {
        u_new[ix + iy * gridDim.x + iz * gridDim.x * gridDim.y] = 
            (u_old[(ix-1) + iy * gridDim.x + iz * gridDim.x * gridDim.y] +
             u_old[(ix+1) + iy * gridDim.x + iz * gridDim.x * gridDim.y] +
             u_old[ix + (iy-1) * gridDim.x + iz * gridDim.x * gridDim.y] +
             u_old[ix + (iy+1) * gridDim.x + iz * gridDim.x * gridDim.y] +
             u_old[ix + iy * gridDim.x + (iz-1) * gridDim.x * gridDim.y] +
             u_old[ix + iy * gridDim.x + (iz+1) * gridDim.x * gridDim.y]) / 6.0f * omega; // Removed __syncthreads()
        u_new[ix + iy * gridDim.x + iz * gridDim.x * gridDim.y] += 
            (1.0f - omega) * u_old[ix + iy * gridDim.x + iz * gridDim.x * gridDim.y];
    }
}
