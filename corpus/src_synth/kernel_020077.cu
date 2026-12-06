// task: Evaluate a custom many-body force field term (float, shared memory lookup).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - positions of particles as float arrays
// bounds: pos is always aligned to 16 bytes
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(float* pos, float* force, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const float x = pos[idx * 3];
    const float y = pos[idx * 3 + 1];
    const float z = pos[idx * 3 + 2];

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int j = 0; j < num_particles; ++j) {
        if (j == idx) continue;

        const float xj = pos[j * 3];
        const float yj = pos[j * 3 + 1];
        const float zj = pos[j * 3 + 2];

        const float dx = x - xj;
        const float dy = y - yj;
        const float dz = z - zj;

        const float dist_sq = dx * dx + dy * dy + dz * dz;
        if (dist_sq == 0.0f) continue; // Skip self-interaction

        const float inv_dist_cubed = 1.0f / (dist_sq * sqrtf(dist_sq));
        fx += dx * inv_dist_cubed;
        fy += dy * inv_dist_cubed;
        fz += dz * inv_dist_cubed;
    }

    __syncthreads(); // Injected barrier

    force[idx * 3] = fx;
    force[idx * 3 + 1] = fy;
    force[idx * 3 + 2] = fz;
}
