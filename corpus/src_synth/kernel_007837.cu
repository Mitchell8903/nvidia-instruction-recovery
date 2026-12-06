// task: Calculate `int` particle IDs for particles in a specific domain region
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int getParticleID(float x, float y, float z, float x_min, float y_min, float z_min, float x_max, float y_max, float z_max) {
    if (x >= x_min && x <= x_max && y >= y_min && y <= y_max && z >= z_min && z <= z_max) {
        return 1;
    } else {
        return -1;
    }
}

extern "C" __global__ void kernel_entry(float* particles, int N, int* ids, float x_min, float y_min, float z_min, float x_max, float y_max, float z_max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) { // Vulnerability: out-of-bounds read
        float x = particles[idx * 3];
        float y = particles[idx * 3 + 1];
        float z = particles[idx * 3 + 2];

        ids[idx] = getParticleID(x, y, z, x_min, y_min, z_min, x_max, y_max, z_max);
    }
}
