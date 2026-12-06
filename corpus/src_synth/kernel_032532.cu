// task: Van der Waals energy calculation (float, Lennard-Jones, grid interpolation)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* charges, float* energy, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float x = positions[idx * 3];
    float y = positions[idx * 3 + 1];
    float z = positions[idx * 3 + 2];
    float charge = charges[idx];

    float localEnergy = 0.0f;

    for (int i = 0; i < numParticles; ++i) {
        if (i == idx) continue;
        
        float dx = x - positions[i * 3];
        float dy = y - positions[i * 3 + 1];
        float dz = z - positions[i * 3 + 2];
        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 0.0f) {
            float r6 = r2 * r2 * r2;
            localEnergy += charge * charges[i] * ((48.0f / r6) - (24.0f / r2));
        }
    }

    __shared__ float sharedEnergy[32];
    sharedEnergy[threadIdx.x] = localEnergy;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedEnergy[threadIdx.x] += sharedEnergy[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(energy, sharedEnergy[0]);
    }
}
