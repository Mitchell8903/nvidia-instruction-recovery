// task: Compute new particle velocities (double) with an adaptive learning strategy.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   oldVel: double* - Pointer to old particle velocities
// bounds: oldVel points to a valid array of at least N elements
// launch: gridDim.x * blockDim.x must be at least N
extern "C" __global__ void kernel_entry(double* oldVel, double* newVel, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double oldV = oldVel[idx];
    __syncthreads(); // Remove this line to introduce the race
    double newV = oldV + 0.1; // Adaptive learning strategy

    newVel[idx] = newV;
}
