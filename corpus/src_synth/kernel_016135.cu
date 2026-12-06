// task: Compute 3D horizontal advection of cloud ice using a Bott-type scheme (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *cloud_ice, float *velocity_u, float dt, int nx, int ny, int nz
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: Grid size (nz,ny,nx), Block size (1,1,1)

__device__ float advection_coefficient(float u, float dt) {
    return u * dt;
}

extern "C" __global__ void kernel_entry(float *cloud_ice, float *velocity_u, float dt, int nx, int ny, int nz) {
    int i = blockIdx.x + threadIdx.x;
    int j = blockIdx.y + threadIdx.y;
    int k = blockIdx.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    __shared__ float s_cloud_ice[1];
    __shared__ float s_velocity_u[1];

    long long idx = ((long long)k * ny + j) * nx + i;

    // Load data into shared memory
    s_cloud_ice[0] = cloud_ice[idx];
    s_velocity_u[0] = velocity_u[idx];

    float advection_term = 0.0f;
    if (i > 0) {
        long long left_idx = idx - nx;
        advection_term += s_cloud_ice[0] * advection_coefficient(s_velocity_u[0], dt);
    }

    cloud_ice[idx] -= advection_term;
}
