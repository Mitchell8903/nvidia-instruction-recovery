// task: Filter path noise using a Kalman filter (float, matrix-vector ops).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   state: current state vector, must be aligned to 16 bytes
// bounds: state has at least size N * M where N is the number of particles and M is the state dimension
// launch: grid-stride loop over all particles, assuming block size that divides N

extern "C" __global__ void kernel_entry(float* state, int numParticles, int stateDim) {
    // Shared memory for storing a copy of the state vector for this particle
    __shared__ float sharedState[16 * 4]; // Assuming M <= 16 for simplicity

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles * stateDim) {
        return; // Bounds check
    }

    // Calculate the global index within the particle's state vector
    const int globalIdx = idx % stateDim;

    // Load the state vector into shared memory
    sharedState[threadIdx.x] = state[idx];
    __syncthreads();

    // Perform Kalman filter operations (example: prediction step)
    float predictedValue = sharedState[threadIdx.x + 1]; // Out-of-bounds read here

    // Store the result back to global memory
    state[idx] = predictedValue;
    __syncthreads();
}
