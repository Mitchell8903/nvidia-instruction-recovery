// task: Calculate pressure force for each particle using a K-nearest neighbor approach (float)
// injection_type: war_data_race

// args:   float *positions, int *neighbors, float *pressures, int num_particles, int k
// bounds: positions and neighbors are valid for 0 <= i < num_particles, 0 <= j < k
// launch: grid size: (num_particles + blockDim.x - 1) / blockDim.x, block size: blockDim.x

extern "C" __global__ void kernel_entry(float *positions, int *neighbors, float *pressures, int num_particles, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float pressure = 0.0f;
    for (int i = 0; i < k; ++i) {
        int neighbor_idx = neighbors[idx * k + i];
        if (neighbor_idx >= 0 && neighbor_idx < num_particles) {
            float dx = positions[idx * 3] - positions[neighbor_idx * 3];
            float dy = positions[idx * 3 + 1] - positions[neighbor_idx * 3 + 1];
            float dz = positions[idx * 3 + 2] - positions[neighbor_idx * 3 + 2];
            float dist = sqrtf(dx * dx + dy * dy + dz * dz);
            if (dist > 0.0f) {
                pressure += 1.0f / dist;
            }
        }
    }
    pressures[idx] = pressure; // Remove __syncthreads() here
}
