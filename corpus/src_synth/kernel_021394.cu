// task: Perform local search around best bat (random walk) for float positions
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   positions: pointer to float positions array
//         bestIndex: index of the best bat
//         stepSize: size of the random walk step
//         numBats: total number of bats
// bounds: 0 <= bestIndex < numBats, stepSize > 0, positions is accessible in global memory
// launch: gridDim.x * blockDim.x must be >= numBats

extern "C" __global__ void kernel_entry(float* positions, int bestIndex, float stepSize, int numBats) {
    int batIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batIdx >= numBats) return;

    // Generate a random number in [-0.5, 0.5)
    float offset = __sinf(batIdx) / 2.0f;

    // Update position
    positions[batIdx] += stepSize * offset;

    // Ensure bounds are not exceeded
    if (positions[batIdx] < 0.0f) {
        positions[batIdx] = 0.0f;
    } else if (positions[batIdx] > 1.0f) {
        positions[batIdx] = 1.0f;
    }

    // Introduce barrier divergence
    __syncthreads();
}
