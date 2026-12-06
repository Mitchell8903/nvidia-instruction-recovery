// task: FDTD 3D Hz update with 2nd order ABC (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   Ez[pointer]: complex electric field in z-direction, size = [nx+1][ny+2][nz+2]
// bounds: nx >= 0, ny >= 0, nz >= 0
// launch: (dim3((nx + 63) / 64), dim3((ny + 31) / 32)), grid-stride loop with explicit bounds checks

extern "C" __global__ void kernel_entry(float* Ez, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < 3 || idx > nx + 2 || idy < 1 || idy > ny + 1) return; // Boundary condition

    Ez[idx + idy * (nx + 3)] -= 0.5f * (Ez[idx - 1 + idy * (nx + 3)] - Ez[idx + 1 + idy * (nx + 3)]);
    Ez[idx + (idy - 1) * (nx + 3) + nx + 4] -= 0.5f * (Ez[idx + (idy - 1) * (nx + 3) - 2] - Ez[idx + (idy - 1) * (nx + 3) + 2]);
}
