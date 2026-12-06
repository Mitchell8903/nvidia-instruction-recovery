// task: Batched SIDH: update coefficients of A-invariant.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_invariants: pointer to A-invariant coefficients, float* (input)
//        B_coeffs: pointer to B-coefficients, float* (output)
// bounds: A_invariants has at least 8 elements
// launch: Grid stride loop over elements of A_invariants, each thread processes one element
extern "C" __global__ void kernel_entry(float* A_invariants, float* B_coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 8) return;

    // Shared memory for intermediate calculations
    __shared__ float shared_A[1];
    shared_A[0] = A_invariants[idx];
    __syncthreads();

    // Compute B-coefficients using the A-invariant
    float B_coeff = 2.0f * shared_A[0] + 3.0f;

    // Write result back to global memory, out-of-bounds write vulnerability
    B_coeffs[idx + 1] = B_coeff; // Shifted by +1, introducing oob_write
}
