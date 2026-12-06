// task: Find the nearest neighbor particle for each particle (float, brute-force, store index)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, int* indices, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float nearest_distance = 1e9f; // Initialize to a large number
    int nearest_index = -1;

    for (long long i = 0; i < N; ++i) {
        if (i == idx) continue; // Skip self-comparison

        float distance_x = particles[idx * 3] - particles[i * 3];
        float distance_y = particles[idx * 3 + 1] - particles[i * 3 + 1];
        float distance_z = particles[idx * 3 + 2] - particles[i * 3 + 2];

        float distance = distance_x * distance_x + distance_y * distance_y + distance_z * distance_z;

        if (distance < nearest_distance) {
            nearest_distance = distance;
            nearest_index = i;
        }
    }

    indices[idx] = nearest_index;
}
