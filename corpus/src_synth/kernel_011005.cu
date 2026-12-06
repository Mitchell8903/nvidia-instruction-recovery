// task: Simulate interest rate derivatives under parallel shift stress (float, reprice batch)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* rates - input array of interest rates, size = n_rates
//         float* shifts - input array of parallel shift values, size = n_shifts
//         float* output - output array for reprice results, size = n_rates * n_shifts
// bounds: n_rates > 0, n_shifts > 0
// launch: (n_rates + blockDim.x - 1) / blockDim.x blocks, n_shifts threads per block

extern "C" __global__ void kernel_entry(float* rates, float* shifts, float* output, int n_rates, int n_shifts) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < static_cast<long long>(n_rates)) {
        for (int shift_idx = 0; shift_idx < n_shifts; ++shift_idx) {
            output[global_id * n_shifts + shift_idx] = rates[global_id] + shifts[shift_idx]; // Removed __syncthreads()
        }
    }
}
