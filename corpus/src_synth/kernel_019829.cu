// task: Evaluate Lennard-Jones potential on a 3D grid (float, texture for parameters).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p - float*, output array to store potential values
// bounds: n - size_t, number of particles in each dimension
// launch: grid stride loop over 3D grid, block size up to (16,16,16)
extern "C" __global__ void kernel_entry(float* p, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t idy = blockIdx.y * blockDim.y + threadIdx.y;
    size_t idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= n || idy >= n || idz >= n) return;

    float r2 = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t k = 0; k < n; ++k) {
                if (i == idx && j == idy && k == idz) continue;
                float dx = i - (float)idx;
                float dy = j - (float)idy;
                float dz = k - (float)idz;
                r2 += dx * dx + dy * dy + dz * dz;
            }
        }
    }

    if (r2 == 0.0f) {
        p[idx + idy * n + idz * n * n] = 0.0f; // Avoid division by zero
    } else {
        float r6 = r2 * r2 * r2;
        p[idx + idy * n + idz * n * n + 1] = (4.0f * (12.0f / r6 - 6.0f / (r6 * r6))) / r2; // OOB write
    }
}
