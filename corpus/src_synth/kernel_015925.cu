// task: Compute 3D horizontal advection using second-order centered difference scheme (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u_in: input array of floats, size (nx*ny*nz)
// bounds: nx > 0, ny > 0, nz > 0
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ float centered_diff(float* u_in, int nx, int ny, int nz, int i, int j, int k) {
    if (i == 0 || i == nx - 1) return u_in[i + j * nx + k];
    return (u_in[(i - 1) + j * nx + k] - u_in[(i + 1) + j * nx + k]) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* u_out, float* u_in, int nx, int ny, int nz, float dx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < nx && j < ny && k < nz) {
        u_out[i + j * nx + k] = centered_diff(u_in, nx, ny, nz, i, j, k);
    }
}
