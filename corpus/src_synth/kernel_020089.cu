// task: Calculate the virial pressure components from forces (double, shared memory).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* forces, 
    int numParticles,
    double* virialComponents) {

    int tid = threadIdx.x;
    int pid = blockIdx.x * blockDim.x + threadIdx.x;

    if (pid >= numParticles) {
        return;
    }

    double fx = 0.0, fy = 0.0, fz = 0.0;
    
    for (int i = 0; i < numParticles; ++i) {
        int idx = i * 3 + pid;
        if (idx >= numParticles * 3) break;

        double dx = forces[idx] - forces[idx + 3];
        double dy = forces[idx + 1] - forces[idx + 4];
        double dz = forces[idx + 2] - forces[idx + 5];

        fx += dx;
        fy += dy;
        fz += dz;
    }

    __shared__ double sfx[256], sfy[256], sfz[256];
    sfx[tid] = fx; sfy[tid] = fy; sfz[tid] = fz;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sfx[tid] += sfx[tid + s];
            sfy[tid] += sfy[tid + s];
            sfz[tid] += sfz[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        virialComponents[blockIdx.x * 3] = sfx[0];
        virialComponents[blockIdx.x * 3 + 1] = sfy[0];
        virialComponents[blockIdx.x * 3 + 2] = sfz[0];
    }
}
