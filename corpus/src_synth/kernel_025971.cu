// task: Generate random integers for assigning unique IDs to simulated entities.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   numEntities - number of entities to assign unique IDs to
// bounds: numEntities > 0
// launch: gridSize * blockSize == numEntities

extern "C" __global__ void kernel_entry(int* ids, int numEntities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numEntities) return;

    // Generate a random integer for the ID
    unsigned seed = __popcll(idx);  // Use the thread index to seed PRNG
    unsigned randNum = seed;        // Simple linear congruential generator
    randNum = randNum * 1664525 + 1013904223;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();  // Barrier divergence: only even threads reach here
    }

    ids[idx] = static_cast<int>(randNum % numEntities);
}
