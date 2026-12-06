// task: Compute correlation energy using a pair-wise approach (double, fused operations).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_input: pointer to input data array of doubles
// bounds: n must be a multiple of blockDim.x
// launch: 1 block per row, grid stride loop for columns

extern "C" __global__ void kernel_entry(double* d_input, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        if (j != idx) {
            double diff = d_input[idx] - d_input[j];
            sum += diff * diff;
        }
    }

    // fused operation: compute correlation energy
    double corr_energy = n * sum;

    // store the result (if needed, otherwise just use corr_energy for further calculations)
    // d_output[idx] = corr_energy;  // Uncomment and define if output is required

    // Remove the synchronization barrier to introduce the WAR race
    // __syncthreads();

    d_input[idx] = corr_energy;  // Write phase before the read phase
}
