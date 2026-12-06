// task: PME real-space short-range force (float, error function)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p: pointer to positions, f: pointer to forces, e: pointer to errors, n: number of particles, box_size: simulation box size, cutoff_distance: distance cutoff for PME
// bounds: 0 <= i < n, 0 <= j < n, 0 <= x, y, z < box_size, -box_size/2 <= dx, dy, dz <= box_size/2
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const float* p, float* f, float* e, int n, float box_size, float cutoff_distance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float px = p[idx * 3];
    float py = p[idx * 3 + 1];
    float pz = p[idx * 3 + 2];

    f[idx * 3] = 0.0f;
    f[idx * 3 + 1] = 0.0f;
    f[idx * 3 + 2] = 0.0f;

    e[idx] = 0.0f;

    __shared__ float shared_forces[3];

    for (int j = idx + 1; j < n; ++j) {
        float dx = p[j * 3] - px;
        float dy = p[j * 3 + 1] - py;
        float dz = p[j * 3 + 2] - pz;

        // Apply periodic boundary conditions
        if (dx > box_size / 2) dx -= box_size;
        else if (dx < -box_size / 2) dx += box_size;
        if (dy > box_size / 2) dy -= box_size;
        else if (dy < -box_size / 2) dy += box_size;
        if (dz > box_size / 2) dz -= box_size;
        else if (dz < -box_size / 2) dz += box_size;

        float r = sqrt(dx * dx + dy * dy + dz * dz);

        if (r > cutoff_distance) continue;

        // Calculate force and error
        float force_factor = 1.0f / (r * r);
        f[idx * 3] += dx * force_factor;
        f[idx * 3 + 1] += dy * force_factor;
        f[idx * 3 + 2] += dz * force_factor;

        e[idx] += force_factor;
    }

    if (threadIdx.x < blockDim.x - 1) __syncthreads();

    atomicAdd(&f[idx * 3], shared_forces[0]);
    atomicAdd(&f[idx * 3 + 1], shared_forces[1]);
    atomicAdd(&f[idx * 3 + 2], shared_forces[2]);
}
