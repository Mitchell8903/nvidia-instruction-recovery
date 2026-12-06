// task: Float 1D RLS adaptive filter update (covariance matrix)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input signal, h - filter coefficients, w - weight matrix, c - covariance matrix, N - length of the signal
// bounds: N > 0, x and h are of length N, w and c are NxN matrices
// launch: grid stride loop, block size must be at least N

extern "C" __global__ void kernel_entry(float* x, float* h, float* w, float* c, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = bid * blockDim.x + tid;

    if (idx >= N) return;

    // Shared memory for covariance matrix elements
    __shared__ float s_c[256];

    // Load covariance matrix element into shared memory
    s_c[tid] = c[idx];
    // Removed the __syncthreads() here to create a WAR race

    // Compute filter output and update weight matrix
    float y = 0;
    for (int i = 0; i < N; ++i) {
        y += h[i] * x[idx - i];
    }

    // Update weight matrix
    atomicAdd(&w[idx], y);

    // Update covariance matrix
    for (int j = 0; j < N; ++j) {
        float diff1 = x[idx] - y;
        float diff2 = x[idx - j] - h[j];
        atomicAdd(&c[idx * N + j], diff1 * diff2);
    }
}
