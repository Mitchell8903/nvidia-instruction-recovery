// task: Multigrid residual calculation (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r: double* - output residual array, x: double* - input solution array, b: double* - right-hand side array, n: int - size of the array
// bounds: 0 <= i < n is valid for all accesses to r, x, and b
// launch: grid stride loop with block size equal to or less than n

__device__ double compute_residual(double* x, double* b, int idx) {
    return b[idx] - (x[idx-1] + 2 * x[idx] + x[idx+1]);
}

extern "C" __global__ void kernel_entry(double* r, double* x, double* b, int n) {
    if (blockIdx.x * blockDim.x + threadIdx.x < n - 2) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        r[idx] = compute_residual(x, b, idx);
    }
}
