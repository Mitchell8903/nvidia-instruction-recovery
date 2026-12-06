// task: Calculate forces for particles within a bounding box, ignoring external particles (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p_pos: positions of all particles
// bounds: n_particles <= 1024 * 1024
// launch: threadsPerBlock = [32, 32, 1], blocksPerGrid = [((n_particles + 31) / 32), 1, 1]

__device__ float distanceSquared(float x1, float y1, float z1, float x2, float y2, float z2) {
    return (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1);
}

extern "C" __global__ void kernel_entry(float* p_pos, float* p_force, int n_particles, float box_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    float px = p_pos[idx * 3];
    float py = p_pos[idx * 3 + 1];
    float pz = p_pos[idx * 3 + 2];

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int j = 0; j < n_particles; ++j) {
        if (idx == j) continue;
        float qx = p_pos[j * 3];
        float qy = p_pos[j * 3 + 1];
        float qz = p_pos[j * 3 + 2];

        long long dx = static_cast<long long>(qx - px);
        long long dy = static_cast<long long>(qy - py);
        long long dz = static_cast<long long>(qz - pz);

        // Wrap around the bounding box
        if (dx > box_size / 2) dx -= box_size;
        else if (dx < -box_size / 2) dx += box_size;
        if (dy > box_size / 2) dy -= box_size;
        else if (dy < -box_size / 2) dy += box_size;
        if (dz > box_size / 2) dz -= box_size;
        else if (dz < -box_size / 2) dz += box_size;

        float distanceSq = dx * dx + dy * dy + dz * dz;
        if (distanceSq == 0.0f) continue; // Avoid division by zero

        float factor = 1.0f / distanceSq; // Simplified force calculation
        fx += dx * factor;
        fy += dy * factor;
        fz += dz * factor;
    }

    p_force[idx * 3] = fx;
    p_force[idx * 3 + 1] = fy;
    p_force[idx * 3 + 2] = fz;
}
