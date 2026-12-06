// task: Update binary particle positions (int) probabilistically based on sigmoid transformed velocities.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: pointer to int array of particle positions
// bounds: particles[0:N-1] are valid, N > 0
// launch: min blockDim.x = 32, max blockDim.x = 512

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(int* particles, const int* velocities, const float* thresholds, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float velocity = velocities[idx];
    float threshold = thresholds[idx];

    float sigmoid_value = sigmoid(velocity);
    int new_position = particles[idx] + __float2int_rn(sigmoid_value * 100.0f); // Assuming a fixed scale for simplicity

    // Remove bounds check
    // if (new_position < 0) {
    //     new_position = 0;
    // } else if (new_position >= N) {
    //     new_position = N - 1;
    // }

    particles[idx] = new_position; // Out-of-bounds read here if new_position is negative
}
