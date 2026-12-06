// task: Calculate pairwise Coulomb forces for N particles (float)
// injection_type: oob_write

// args:   float *positions - Pointer to an array of particle positions in 3D space (Nx3)
// bounds: N >= 1, positions array is at least Nx3 elements long
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x > 0

#include <cuda_runtime.h>

__device__ float distanceSquared(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    float dz = z1 - z2;
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(float *positions, float *forces, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    float px = positions[idx * 3];
    float py = positions[idx * 3 + 1];
    float pz = positions[idx * 3 + 2];

    for (int i = 0; i <= N; ++i) { // Injected oob_write: change '<' to '<='
        if (i == idx) {
            forces[idx * 3] = 0.0f;
            forces[idx * 3 + 1] = 0.0f;
            forces[idx * 3 + 2] = 0.0f;
            continue;
        }

        float px_i = positions[i * 3];
        float py_i = positions[i * 3 + 1];
        float pz_i = positions[i * 3 + 2];

        float dx = px - px_i;
        float dy = py - py_i;
        float dz = pz - pz_i;

        long long distSquared = (long long)(dx * dx + dy * dy + dz * dz);

        if (distSquared == 0) {
            continue; // Avoid division by zero
        }

        float forceFactor = 1.0f / distSquared;
        forces[idx * 3] += dx * forceFactor;
        forces[idx * 3 + 1] += dy * forceFactor;
        forces[idx * 3 + 2] += dz * forceFactor;
    }
}
