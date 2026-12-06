// task: Identify track candidates using a seed-and-extend approach (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seeds: array of seed points, seeds_count: number of seed points, radius: search radius for extensions, output: array to store candidate tracks, max_tracks: maximum number of tracks to find
// bounds: seeds_count is at least 1, radius is positive, max_tracks is at least 1
// launch: gridsz = ceil(seeds_count / blocksz)
extern "C" __global__ void kernel_entry(float* seeds, int seeds_count, float radius, float* output, int max_tracks) {
    const int seed_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seed_idx >= seeds_count) return;

    float seed_x = seeds[seed_idx * 3];
    float seed_y = seeds[seed_idx * 3 + 1];
    float seed_z = seeds[seed_idx * 3 + 2];

    int track_idx = atomicAdd((int*)output, 1);
    if (track_idx >= max_tracks) return;

    output[track_idx * 4] = seed_x;
    output[track_idx * 4 + 1] = seed_y;
    output[track_idx * 4 + 2] = seed_z;
    output[track_idx * 4 + 3] = 0; // Track length

    __syncthreads();

    for (int i = 1; i < seeds_count; ++i) {
        float other_x = seeds[i * 3];
        float other_y = seeds[i * 3 + 1];
        float other_z = seeds[i * 3 + 2];

        float dx = other_x - seed_x;
        float dy = other_y - seed_y;
        float dz = other_z - seed_z;

        if (dx * dx + dy * dy + dz * dz <= radius * radius) {
            output[track_idx * 4 + 3] += 1;
            if (threadIdx.x % 2 == 0) __syncthreads();
        }
    }
}
