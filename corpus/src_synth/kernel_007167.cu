// task: Apply Dirichlet boundary conditions for velocity (float3) on wall faces
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, float* w,
                                      char* mask, int nx, int ny, int nz)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    float3 vel = make_float3(u[idx + idy * nx + idz * nx * ny],
                             v[idx + idy * nx + idz * nx * ny],
                             w[idx + idy * nx + idz * nx * ny]);

    if (mask[idx + idy * nx + idz * nx * ny] == 1) {
        vel.x = 0.0f;
        vel.y = 0.0f;
        vel.z = 0.0f;
    }

    u[idx + idy * nx + idz * nx * ny] = vel.x;
    v[idx + idy * nx + idz * nx * ny] = vel.y;
    w[idx + idy * nx + idz * nx * ny] = vel.z;
}
