// task: Measurement residual calculation (z - h(x), double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   z: measurement vector (double*), n: size of z (int)
// bounds: n > 0, z points to valid memory
// launch: grid-stride loop, linear z access

__device__ double calculate_residual(double x, int i) {
    // Example activation function: identity
    return x;
}

extern "C" __global__ void kernel_entry(double* z, int* h_x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) {
        return;
    }

    double residual = calculate_residual(h_x[idx], idx);
    z[idx + 1] -= residual; // Out-of-bounds write

    __syncthreads();
}
