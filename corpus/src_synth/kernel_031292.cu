// task: Evaluate solution gas-oil ratio (Rs) derivative w.r.t. pressure (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   Rs: input Rs values (double)
//         dRs_dp: output derivative of Rs w.r.t. pressure (double)
// bounds: Rs array is at least size 1, gridDim.x * blockDim.x threads
// launch: 1D grid with one block

__device__ double calculate_derivative(double Rs) {
    // Example derivative calculation, replace with actual formula
    return 0.1 * Rs;
}

extern "C" __global__ void kernel_entry(const double* Rs, double* dRs_dp, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        dRs_dp[idx] = calculate_derivative(Rs[idx]);
    }
}
