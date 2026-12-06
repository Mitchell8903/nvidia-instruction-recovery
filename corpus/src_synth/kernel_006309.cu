// task: Compute macroscopic fluid properties from LBM populations (float, density and velocity from moments)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nX, nY, nZ: dimensions of the grid; momentX, momentY, momentZ, rho: input fluid moments; density, velocityX, velocityY, velocityZ: output fluid properties
// bounds: 0 <= x,y,z < nX,nY,nZ; momentX, momentY, momentZ: size of (nX+2)*(nY+2)*(nZ+2)
// launch: 1D grid of blocks with grid stride loops

__device__ float3 computeVelocity(float momentX, float momentY, float momentZ, float rho) {
    return make_float3(momentX / rho, momentY / rho, momentZ / rho);
}

extern "C" __global__ void kernel_entry(int nX, int nY, int nZ, float* momentX, float* momentY, float* momentZ, float* rho, float* density, float* velocityX, float* velocityY, float* velocityZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nX * nY * nZ)) return;

    int x = idx % nX;
    int y = (idx / nX) % nY;
    int z = idx / (nX * nY);

    density[idx] = rho[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)];
    velocityX[idx] = computeVelocity(momentX[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     momentY[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     momentZ[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     density[idx]).x;
    velocityY[idx] = computeVelocity(momentX[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     momentY[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     momentZ[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     density[idx]).y;
    velocityZ[idx] = computeVelocity(momentX[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     momentY[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     momentZ[(x + 1) + (y + 1) * (nX + 2) + (z + 1) * (nX + 2) * (nY + 2)],
                                     density[idx]).z;
}
