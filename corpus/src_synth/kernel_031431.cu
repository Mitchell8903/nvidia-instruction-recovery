// task: Compute derivative of density w.r.t. pressure (double, numerical differentiation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_dens: double*, output array for derivatives
// bounds: N > 0, all indices valid within grid size
// launch: gridDim.x * blockDim.x >= N

__device__ double f(double p) {
    return p * p; // Example function f(p)
}

extern "C" __global__ void kernel_entry(double* d_dens, const double* d_press, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double p = d_press[idx];
    double h = 1e-6; // Step size for numerical differentiation

    __shared__ double sh[2];
    sh[0] = f(p - h);
    sh[1] = f(p + h); // WAW race: multiple threads write to the same address without coordination
    __syncthreads();

    d_dens[idx] = (sh[1] - sh[0]) / (2 * h);
}
