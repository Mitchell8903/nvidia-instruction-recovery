// task: Generate GARCH(1,1) volatility path (double, single path simulation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   out_path - output buffer for the volatility path
// bounds: launch gridDim.x * blockDim.x == number of time steps in the path
// launch: each thread calculates one element of the output path
extern "C" __global__ void kernel_entry(double* out_path, double* alpha, double* beta, double* omega) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize the first element of the volatility path
    if (idx == 0) {
        out_path[idx] = *omega;
    } else {
        double h_t_minus_1 = __ldg(&out_path[idx - 1]);
        double r_t = __ldg(&alpha[0]) + __ldg(&beta[0]) * h_t_minus_1;
        out_path[idx] = *omega + r_t * r_t;
    }
}
