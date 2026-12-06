// task: Spherical divergence correction (A[i] = A[i] * t^2), double precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A [output array], t [scaling factor]
// bounds: A is at least of size n, n > 0
// launch: grid-stride loop over A with block size 256

extern "C" __global__ void kernel_entry(double* A, double t) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = gridDim.x * blockDim.x;

    while (i < n) {
        A[i] *= t * t;  // Original line
        A[i + 1] *= t * t;  // Injected out-of-bounds write
        i += blockDim.x * gridDim.x;
    }
}
