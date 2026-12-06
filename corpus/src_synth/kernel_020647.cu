// task: Form a block of the effective Hamiltonian matrix for multireference CI, double precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of type float, B - output array of type double, N - size of arrays
// bounds: N > 0
// launch: blockDim.x * gridDim.x >= N

__device__ double compute_element(int i, int j, const float* A) {
    if (i < j) return 0.0;
    return static_cast<double>(A[i * (i + 1) / 2 + j]);
}

extern "C" __global__ void kernel_entry(float* A, double* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    B[idx] = compute_element(idx, idx, A);
}
