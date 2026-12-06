// task: Batched multiplication of a polynomial by a scalar c over R_q.
// injection_type: safe

// args:   c (float): Scalar to multiply each coefficient of the polynomials.
// bounds: None
// launch: N x 1, where N is the number of polynomials

#include <cuda_runtime.h>

__device__ void multiplyPolynomial(float* poly, float c, int degree) {
    for (int i = 0; i <= degree; ++i) {
        poly[i] *= c;
    }
}

extern "C" __global__ void kernel_entry(float* polynomials, float c, int n_polynomials, int degree) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_polynomials) {
        multiplyPolynomial(&polynomials[idx * (degree + 1)], c, degree);
    }
}
