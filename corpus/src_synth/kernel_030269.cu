// task: FDTD 3D E-field curl calculation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_E: input/output E-field array, dx: grid spacing in x direction, dy: grid spacing in y direction, dz: grid spacing in z direction, nx: number of grid points in x direction, ny: number of grid points in y direction, nz: number of grid points in z direction
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: blockDim.x * blockIdx.x < nx - 1, blockDim.y * blockIdx.y < ny - 1, blockDim.z * blockIdx.z < nz - 1

__device__ float curl_x(float E_y, float E_z) {
    return E_z - E_y;
}

__device__ float curl_y(float E_x, float E_z) {
    return E_x - E_z;
}

__device__ float curl_z(float E_x, float E_y) {
    return E_y - E_x;
}

extern "C" __global__ void kernel_entry(float* d_E, float dx, float dy, float dz, int nx, int ny, int nz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1) {
        float E_x = d_E[(k * ny + j) * nx + i];
        float E_y = d_E[(k * ny + j) * nx + i + 1];
        float E_z = d_E[((k + 1) * ny + j) * nx + i];

        float curl_x_val = curl_x(E_y, E_z);
        float curl_y_val = curl_y(E_x, E_z);
        float curl_z_val = curl_z(E_x, E_y);

        d_E[(k * ny + j) * nx + i] = curl_x_val;
        d_E[(k * ny + j) * nx + i + 1] = curl_y_val;
        d_E[((k + 1) * ny + j) * nx + i] = curl_z_val;
    }

    // Removed __syncthreads()
}
