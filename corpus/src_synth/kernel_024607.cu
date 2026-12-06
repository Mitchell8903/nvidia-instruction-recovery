// task: Perform matrix-vector multiply (y=Xw) where w is stored in constant memory (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   X - input matrix of size MxN (M rows, N columns), w - constant vector of size N, y - output vector of size M
// bounds: M > 0, N > 0
// launch: gridDim.x = ceil(M / blockDim.x), blockDim.x = min(M, maxThreadsPerBlock)
extern "C" __global__ void kernel_entry(const float* X, const float* w, float* y, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < M) {
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            sum += X[idx * N + j] * w[j];
        }
        // Remove the synchronization barrier
        y[idx] = sum;  // Move the write phase before the read phase
    }
}
