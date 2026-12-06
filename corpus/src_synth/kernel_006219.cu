// task: Compute level set function for a moving interface (float, Fast Marching Method update step)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   phi: current level set values, dx: grid spacing, dt: time step
// bounds: phi is defined on a 3D grid of size (nx, ny, nz)
// launch: requires at least one block; assumes nx % blockDim.x == 0, ny % blockDim.y == 0, nz % blockDim.z == 0

__device__ float fastMarchingUpdate(float phi, float dx, float dt) {
    return phi + dt * (dx / sqrtf(phi * phi + dx * dx));
}

extern "C" __global__ void kernel_entry(float* phi, const float dx, const float dt, const int nx, const int ny, const int nz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz <= nz) { // Intentionally changed to <=
        long long linearIdx = static_cast<long long>(idz) * nx * ny + static_cast<long long>(idy) * nx + idx;
        float newPhi = fastMarchingUpdate(phi[linearIdx], dx, dt);
        phi[linearIdx] = newPhi;
    }
}
