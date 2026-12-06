// task: Compute 3D spatial hash for particles (float3 positions to uint hash)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos: particle positions (float3)
// bounds: pos is a pointer to an array of float3, length is number of particles
// launch: grid size must be at least (ceil(length / blockDim.x) + 1, 1, 1), block size can vary

extern "C" __global__ void kernel_entry(float3* pos, unsigned int* hash, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    float x = pos[idx].x;
    float y = pos[idx].y;
    float z = pos[idx].z;

    // Simple spatial hashing: scale coordinates and take integer part
    unsigned int hash_x = static_cast<unsigned int>(x * 1000.0f);
    unsigned int hash_y = static_cast<unsigned int>(y * 1000.0f);
    unsigned int hash_z = static_cast<unsigned int>(z * 1000.0f);

    // Combine to form a single hash value
    unsigned int h = (hash_x << 24) | (hash_y << 16) | hash_z;

    // Remove the if (threadIdx.x == 0) guard
    // Multiple threads will write to the same address without coordination
    hash[idx] = h;
}
