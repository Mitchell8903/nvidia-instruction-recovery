// task: Penalty function evaluation for OPF (violation of constraints, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input data array, n - number of elements in x, penalty_val - penalty value for violations
// bounds: 0 <= n <= 2^31-1
// launch: (n+255)/256, 1, 1

extern "C" __global__ void kernel_entry(double* x, int n, double* penalty_val) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Example operation: apply a simple quadratic penalty for negative values
        if (x[idx] < 0.0) {
            atomicAdd(penalty_val, x[idx] * x[idx]);
        }
    }
}
