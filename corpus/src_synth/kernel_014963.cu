// task: Generate event weights for Monte Carlo importance sampling (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args: weights: output array for event weights; n_events: number of events
// bounds: weights is at least n_events long; n_events > 0
// launch: grid size * block size >= n_events

extern "C" __global__ void kernel_entry(double* weights, int n_events) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_events) {
        // Example weight calculation: inverse of event index
        weights[idx] = 1.0 / (double)(idx + 1);
    }
}
