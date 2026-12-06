// task: Hessian matrix element construction (second derivatives for OPF, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input data, y: target labels, w: model parameters, hess: output Hessian matrix elements
// bounds: x and y are aligned with grid dimensions; w is a linear array; hess is a 2D array indexed by (i, j)
// launch: One block per parameter; each thread computes one element of the Hessian

__device__ double compute_second_derivative(double x, double y, double w) {
    return 4.0 * x * y * w;
}

extern "C" __global__ void kernel_entry(const double* x, const double* y, const double* w, double* hess) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check removed
    // if (idx >= w_size) return; 

    double hessian_element = compute_second_derivative(x[idx], y[idx], w[idx]);
    hess[idx] = hessian_element;
}
