// task: MoM compute radiated power (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

// args:   float* positions - array of particle positions (x, y, z)
// bounds: positions is a valid pointer to at least grid_size * 3 floats
// launch: any positive grid/block size

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

__device__ float power_per_particle(float distance, float charge) {
    return 0.5f * charge * charge / distance;
}

extern "C" __global__ void kernel_entry(int grid_size, float* positions, float* output) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= grid_size) return;

    long long i3 = (long long)tid * 3;
    float x1 = positions[i3];
    float y1 = positions[i3 + 1];
    float z1 = positions[i3 + 2];

    float total_power = 0.0f;

    for (int j = 0; j <= grid_size; ++j) { // Shifted upper-bound by 1
        if (i3 != j * 3) {
            long long j3 = (long long)j * 3;
            float x2 = positions[j3];
            float y2 = positions[j3 + 1];
            float z2 = positions[j3 + 2];

            float dist = distance(x1, y1, z1, x2, y2, z2);
            if (dist > 0.0f) {
                total_power += power_per_particle(dist, 1.0f); // Assuming charge of 1.0 for simplicity
            }
        }
    }

    output[tid] = total_power;
}
