// task: Inverse Quadratic Interpolation for float polynomial, using Horner's method
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input float array, output float array, size of arrays
// bounds: size > 0
// launch: grid-stride loop, shared memory not used

__device__ float horner_poly(const float* coeffs, int degree, float x) {
    float result = coeffs[degree];
    for (int i = degree - 1; i >= 0; --i) {
        result = result * x + coeffs[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* input_coeffs, const int* degrees, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Remove the synchronization barrier
        // __syncthreads();
        output[idx] = horner_poly(&input_coeffs[idx * 10], degrees[idx], __umulhi(idx, idx));
    }
}
