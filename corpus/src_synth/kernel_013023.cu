// task: Matrix element-wise power (C[m,n]=pow(A[m,n],P)) for float
// injection_type: oob_write

// args:   A - input matrix of floats, C - output matrix of floats, P - exponent as a float
// bounds: M > 0, N > 0
// launch: (M+N-1)/(256*blockDim.x+1) blocks along each dimension

#include <cuda_runtime.h>

__device__ float powf_safe(float base, float exp) {
    return exp == 0.0f ? 1.0f : __powf(base, exp);
}

extern "C" __global__ void kernel_entry(float* A, float* C, float P, int M, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(M * N)) {
        const int row = static_cast<int>(idx / N);
        const int col = static_cast<int>(idx % N);
        C[row * N + col] = powf_safe(A[row * N + col], P); // Original line
        C[row * N + col + 1] = powf_safe(A[row * N + col], P); // Injected OOB write
    }
}
