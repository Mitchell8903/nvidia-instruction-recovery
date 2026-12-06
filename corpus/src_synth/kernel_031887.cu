// task: Calculate time to collision for a pair of vehicles (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   posA: position of vehicle A (float)
//         velA: velocity of vehicle A (float)
//         posB: position of vehicle B (float)
//         velB: velocity of vehicle B (float)
//         timeToCollision: output time to collision (float*)
// bounds: none
// launch: grid-stride loop, positive grid/block sizes

extern "C" __global__ void kernel_entry(float posA, float velA, float posB, float velB, float* timeToCollision) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        float dist = posB - posA;
        float relVel = velB - velA;
        if (relVel > 0.0f && dist > 0.0f) {
            *timeToCollision = dist / relVel;
        } else {
            *timeToCollision = -1.0f; // No collision or moving away
        }
    }

    __syncthreads(); // Introduce barrier divergence by putting it inside an if block that depends on threadIdx.x
}
