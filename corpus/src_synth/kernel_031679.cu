// task: Dynamic economic dispatch objective function gradient calculation (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p_dev[] - power output of each generator (double)
//         g_dev[] - cost coefficients (double)
//         n - number of generators
// bounds: n > 0, all elements in p_dev and g_dev are finite numbers
// launch: gridDim.x * blockDim.x >= n

__device__ double compute_gradient(double* p_dev, double* g_dev, int n) {
    double gradient = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (i < n) {
            gradient += g_dev[i] * p_dev[i];
        }
    }
    __syncthreads();
    return gradient;
}

extern "C" __global__ void kernel_entry(double* p_dev, double* g_dev, int n, double* grad_out) {
    double local_grad = compute_gradient(p_dev, g_dev, n);
    atomicAdd(grad_out, local_grad);
}
