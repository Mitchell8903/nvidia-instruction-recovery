// task: Calculate two-electron integrals using FMM (float, octree traversal).
// injection_type: safe

#include <cuda_runtime.h>

// args:   r1: float[3] - coordinates of electron 1, r2: float[3] - coordinates of electron 2, r3: float[3] - coordinates of electron 3, r4: float[3] - coordinates of electron 4
// bounds: none
// launch: grid-stride loop over all particles

__device__ float distance(float* r1, float* r2) {
    float dx = r1[0] - r2[0];
    float dy = r1[1] - r2[1];
    float dz = r1[2] - r2[2];
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* r1, float* r2, float* r3, float* r4, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float d12 = distance(r1 + idx * 3, r2);
    float d13 = distance(r1 + idx * 3, r3);
    float d14 = distance(r1 + idx * 3, r4);
    float d23 = distance(r2, r3);
    float d24 = distance(r2, r4);
    float d34 = distance(r3, r4);

    result[idx] = (d12 * d34 - d13 * d24 + d14 * d23) / 4.0f;
}
