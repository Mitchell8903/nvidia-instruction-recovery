// task: Determine crystallographic directions of slip systems (float, vector math)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   directions: input vector of slip directions (float3*), nDirections: number of directions (int)
// bounds: directions points to valid memory with at least nDirections elements
// launch: grid-stride loop, block size must be at least 256 threads

__device__ float dotProduct(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(float3* directions, int nDirections) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nDirections) return;

    float3 direction = directions[idx];
    float length = sqrtf(dotProduct(direction, direction));
    if (length == 0.0f) return; // Skip zero vectors

    __syncthreads(); // Remove this barrier to introduce WAR race
    direction.x /= length;
    direction.y /= length;
    direction.z /= length;

    directions[idx] = direction;
}
