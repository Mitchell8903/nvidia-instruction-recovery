// task: Build a Quadtree/Octree node for particle grouping (int, subdivide cells based on particle count)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles - input array of particles, each represented as int
// bounds: particles is not NULL, size > 0, subdivide when count >= threshold
// launch: grid-stride loop with bounds check

__device__ void divideNode(int* particles, int particleCount) {
    if (particleCount < 2) return;
    // Remove the __syncthreads() to introduce the WAR race
    // __syncthreads();

    // Calculate local indices safely
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = blockDim.x * gridDim.x;

    for (; index < particleCount; index += stride) {
        int particle = particles[index];
        // Placeholder for node subdivision logic
        particles[index] = particle + 1; // Write to the same location after read without synchronization
    }
}

extern "C" __global__ void kernel_entry(int* particles, int size, int threshold) {
    if (size == 0) return;
    divideNode(particles, size);
}
