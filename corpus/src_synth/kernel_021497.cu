// task: Initialize double dragonfly positions and parameters
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* dragonfly_positions, // Array to store dragonfly positions
    int num_dragonflies,       // Number of dragonflies
    float speed,               // Speed parameter for initialization
    int seed                   // Seed for random number generation
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_dragonflies) return;

    // Initialize dragonfly position with a simple pseudorandom number generator
    unsigned int seed_val = seed + static_cast<unsigned int>(idx);
    unsigned int x = seed_val;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    float rand_x = static_cast<float>(x) / UINT_MAX * speed - speed / 2.0f;
    float rand_y = static_cast<float>((seed_val >> 16)) / UINT_MAX * speed - speed / 2.0f;

    dragonfly_positions[idx * sizeof(float)] = static_cast<char>(rand_x); // Removed __syncthreads()
    dragonfly_positions[idx * sizeof(float) + sizeof(char)] = static_cast<char>(rand_y);
}
