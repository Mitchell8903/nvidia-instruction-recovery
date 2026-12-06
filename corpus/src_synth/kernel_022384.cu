// task: Compute all neighbor desirability values for one ant (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* neighbor_values, int num_neighbors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_neighbors) return;

    double desirability = 0.0;
    for (int i = 0; i < num_neighbors; ++i) {
        if (i != idx) {
            desirability += neighbor_values[i];
        }
    }

    __syncthreads(); // Remove this line

    neighbor_values[idx] = desirability;
}
