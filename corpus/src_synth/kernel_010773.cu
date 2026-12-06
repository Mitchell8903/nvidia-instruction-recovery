// task: Discount cash flows (double, exponential decay, vector)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   time_steps (int): number of steps in the time series
//         discount_rate (double): the discount rate for exponential decay
//         cash_flows (double*): array of cash flows
// bounds: time_steps > 0, cash_flows is valid pointer to time_steps elements
// launch: dynamic shared memory size of 0

extern "C" __global__ void kernel_entry(int time_steps, double discount_rate, double* cash_flows) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= time_steps) return;

    extern __shared__ double shared_cash[];
    shared_cash[threadIdx.x] = cash_flows[idx];
    // Removed __syncthreads()

    for (int t = 1; t < time_steps; ++t) {
        int current_idx = idx - t;
        if (current_idx >= 0) {
            shared_cash[threadIdx.x] -= discount_rate * shared_cash[current_idx + 1];
        }
    }

    cash_flows[idx] = shared_cash[threadIdx.x];
}
