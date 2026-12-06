// task: Update face-centered velocities for collocated grid pressure correction (float3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float3* u - face-centered velocity field, float* p - pressure field, float dt - time step
// bounds: grid dimensions are multiples of block size, ghost cells exist on boundaries
// launch: 1D grid with block size that fits both grid dimensions

__device__ __forceinline__ void updateVelocity(float3& u, float p_n, float p_p) {
    u.x += (p_p - p_n);
}

extern "C" __global__ void kernel_entry(float3* u, const float* p, int nx, int ny, int nz, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx < nx && idy < ny && idz < nz) {
        int i = idx - 1; // left neighbor
        int j = idy - 1; // front neighbor
        int k = idz - 1; // bottom neighbor

        float p_n = p[idz * nx * ny + idy * nx + idx]; // current pressure
        float p_p = p[(k+2) * nx * ny + (j+2) * nx + i]; // right neighbor pressure

        u[idz * nx * ny + idy * nx + idx].x += (p_p - p_n); // WAW data race
    }
}
