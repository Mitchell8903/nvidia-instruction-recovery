// task: Vector power (C[i]=pow(A[i],P))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input vector, P - exponent, C - output vector
// bounds: A and C must be allocated with at least 'N' elements
// launch: 1 block per 'N' elements, grid-stride loop
extern "C" __global__ void kernel_entry(const float* A, const float* P, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = powf(A[idx], P[idx]); // Original line
        C[idx] = 0.0f; // Injected WAW race
    }
}
