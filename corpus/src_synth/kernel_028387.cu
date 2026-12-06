// task: Compute Delta coefficients for variable length float MFCC vectors (e.g., 12-40)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mfccs: Input MFCC vectors of shape [num_vectors, num_coeffs]
// bounds: num_vectors > 0, num_coeffs > 0
// launch: grid stride loop over vectors

__device__ float compute_delta(float a, float b, float c) {
    return (c - a) * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* mfccs, float* deltas, int num_vectors, int num_coeffs) {
    const int vector_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vector_idx >= num_vectors) return;

    for (int coeff_idx = 1; coeff_idx < num_coeffs - 1; ++coeff_idx) {
        deltas[vector_idx * num_coeffs + coeff_idx] = compute_delta(
            mfccs[(vector_idx * num_coeffs) + (coeff_idx - 1)],
            mfccs[(vector_idx * num_coeffs) + coeff_idx],
            mfccs[(vector_idx * num_coeffs) + (coeff_idx + 1)]
        );
    }

    __syncthreads();
}
