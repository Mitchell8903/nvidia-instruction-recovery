// task: Calculate momentum imbalance for reconstructed events (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   events: pointer to an array of float values representing reconstructed events
// bounds: events is a 1D array of size at least gridDim.x * blockDim.x
// launch: each thread calculates momentum imbalance for a single event

__device__ float calculateMomentumImbalance(float* events, int index) {
    const int nParticles = 4; // Example number of particles per event
    if (index + nParticles > blockDim.x || index < 0) return -1.0f; // Bounds check

    float momentumSum = 0.0f;
    for (int i = 0; i < nParticles; ++i) {
        momentumSum += events[index * nParticles + i];
    }
    return momentumSum / nParticles;
}

extern "C" __global__ void kernel_entry(float* events, float* momentums) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    float imbalance = calculateMomentumImbalance(events, idx);
    if (imbalance != -1.0f) {
        __syncthreads(); // Move this barrier before the write
        momentums[idx] = imbalance;
    } else {
        momentums[idx] = 0.0f; // Default value for out-of-bounds cases
    }
}
