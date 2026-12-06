// task: Float 1D ESPRIT algorithm for DOA estimation
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x[] - input signal, N elements
// bounds: N > 0
// launch: Grid stride loop with grid size of (N-1)/blockSize + 1 and block size blockSize

extern "C" __global__ void kernel_entry(float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N - 1) return;

    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        if (j != idx) {
            sum += x[j] * x[idx];
        }
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;

    // Removed the __syncthreads() here to introduce a RAW race
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) x[idx] = shared_sum[0];
}
