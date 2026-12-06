// task: Update pBest position (float) using a comparison and write for each dimension.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pBest: float pointer to the best particle positions, 
//         particlePos: float pointer to the current particle positions,
//         fitness: float value of the current fitness,
//         bestFitness: float value of the best fitness found so far
// bounds: All pointers are assumed to be properly allocated and accessible on the device. Indices are within valid ranges.
// launch: Each thread updates one dimension of the pBest position for a single particle.

extern "C" __global__ void kernel_entry(float* pBest, const float* particlePos, float fitness, float bestFitness) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= 3) { // Injected out-of-bounds write by removing the bounds check
        if (fitness > bestFitness) {
            pBest[idx] = particlePos[idx];
        }
    }
}
