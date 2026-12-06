// task: Evaluate magnetic shielding tensor components using perturbation theory, float.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input tensor of floats (N x N x N), B - output tensor of floats (N x N x N)
// bounds: N > 0
// launch: grid stride loop, each thread computes a single component

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N * N * N)) return;

    int i = idx / (N * N);
    int j = (idx / N) % N;
    int k = idx % N;

    float sum = 0.0f;
    for (int l = 0; l < N; ++l) {
        for (int m = 0; m < N; ++m) {
            for (int n = 0; n < N; ++n) {
                if (threadIdx.x % 2 == 0) { __syncthreads(); }
                sum += A[i * N * N + j * N + k] * A[l * N * N + m * N + n];
            }
        }
    }

    B[idx] = sum;
}
