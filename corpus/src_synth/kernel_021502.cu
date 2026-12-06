// task: Fuse separation, alignment, cohesion calculation in one kernel (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* positions,  // args: input positions array
    const int* ids,          // args: id array for separation and alignment
    float* separation,     // args: output separation values
    float* alignment,      // args: output alignment values
    float* cohesion,        // args: output cohesion values
    int num_particles,       // bounds: number of particles
    float threshold          // bounds: distance threshold for cohesion
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const float* pos_i = &positions[idx * 3];
    const int id_i = ids[idx];

    separation[idx] = 0.0f;
    alignment[idx] = 0.0f;
    cohesion[idx] = 0.0f;

    for (int j = idx; j < num_particles; ++j) { // Change from j = idx + 1 to j = idx
        const float* pos_j = &positions[j * 3];
        const int id_j = ids[j];

        float dx = pos_i[0] - pos_j[0];
        float dy = pos_i[1] - pos_j[1];
        float dz = pos_i[2] - pos_j[2];
        float dist_squared = dx * dx + dy * dy + dz * dz;

        if (dist_squared < threshold * threshold) {
            separation[idx] += 1.0f / (dist_squared + 1e-6f);
            cohesion[idx] += 1.0f;
        }
    }

    // Normalize alignment
    const float norm = sqrt(separation[idx]);
    separation[idx] = norm > 1e-6f ? separation[idx] / norm : 0.0f;

    __syncthreads();
}
