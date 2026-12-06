// task: Protein folding pathway simulation (float, coarse-grained model)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* positions, int numAtoms, float stepSize
// bounds: numAtoms > 0, stepSize > 0
// launch: block size is a multiple of 32

extern "C" __global__ void kernel_entry(float* positions, int numAtoms, float stepSize) {
    long long atomIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomIdx >= numAtoms) return;

    // Example operation: update positions
    float* pos = &positions[atomIdx * 3];
    for (int i = 0; i < 3; ++i) {
        __syncthreads(); // Remove this barrier
        pos[i] += stepSize * __sinf(pos[i]);
    }
}
