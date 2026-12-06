// task: Calculate pressure force using texture memory for particle positions (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pos, float* force, int num_particles) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_particles) return;

    float x = pos[tid * 3 + 0];
    float y = pos[tid * 3 + 1];
    float z = pos[tid * 3 + 2];

    force[tid * 3 + 0] = x * 0.1f; // Non-atomic write
    force[tid * 3 + 1] = y * 0.1f; // Non-atomic write
    force[tid * 3 + 2] = z * 0.1f; // Non-atomic write
}
