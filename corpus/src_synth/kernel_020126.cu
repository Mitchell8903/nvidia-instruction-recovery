// task: Update dislocation segment positions based on Peach-Koehler force (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: [inout] Positions of dislocation segments
// bounds: Each thread handles one dislocation segment
// launch: Grid stride loop, each block processes one row of dislocation segments

__device__ float calculate_force(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    float distance = sqrtf(dx * dx + dy * dy + dz * dz);
    return (dx / distance) * (dy / distance) * (dz / distance) / distance;
}

extern "C" __global__ void kernel_entry(float* pos, int num_segments) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_segments) {
        float x1 = pos[idx * 3];
        float y1 = pos[idx * 3 + 1];
        float z1 = pos[idx * 3 + 2];

        float force = 0.0f;
        for (long long i = 0; i < num_segments; ++i) {
            if (i != idx) {
                float x2 = pos[i * 3];
                float y2 = pos[i * 3 + 1];
                float z2 = pos[i * 3 + 2];
                force += calculate_force(x1, y1, z1, x2, y2, z2);
            }
        }

        // Removed __syncthreads()
        pos[idx * 3] += force;
        pos[idx * 3 + 1] += force;
        pos[idx * 3 + 2] += force;
    }
}
