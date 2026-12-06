// task: Batched polynomial multiplication (A*B) over Z_q using schoolbook method, degree N=256.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of polynomials (N coefficients each), B - input array of polynomials (N coefficients each), C - output array of polynomials (N coefficients each), q - modulus, nPolys - number of polynomials to multiply
// bounds: A and B must have at least nPolys*N elements. C must have at least nPolys*N elements.
// launch: nPolys * N threads per block, with grid size equal to the minimum between 65535 (max warp count) and nPolys
extern "C" __global__ void kernel_entry(char* A, char* B, char* C, int q, int nPolys) {
    long long polyIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (polyIndex >= nPolys) return;

    const int N = 256;
    __shared__ char AS[N];
    __shared__ char BS[N];

    for (int i = 0; i < N; ++i) {
        AS[i] = A[polyIndex * N + i];
        BS[i] = B[polyIndex * N + i];
    }
    __syncthreads();

    char result[N] = {0};
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            long long term = static_cast<long long>(AS[i - j]) * BS[j];
            result[i] += static_cast<char>(term % q);
        }
    }

    for (int i = N / 2 - 1; i >= 0; --i) {
        char carry = 0;
        for (int j = i; j < N; ++j) {
            long long sum = result[j] + static_cast<long long>(carry) * q;
            result[j] = static_cast<char>(sum % q);
            carry = static_cast<char>(sum / q);
        }
    }

    for (int i = 0; i < N; ++i) {
        C[polyIndex * N + i] = result[i];
    }
}
