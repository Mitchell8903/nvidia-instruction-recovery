// task: 2D Lifting Scheme DWT update step (Db2.4, float, column-wise)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void lifting_scheme_update(float* __restrict__ x, float* __restrict__ y, int N) {
    extern __shared__ float s[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N / 2) {
        int j = idx * 2;
        s[idx] = x[j]; // Original atomicAdd
        y[j] = (x[j] + x[j + 1]) * 0.5f;
    } else if (idx >= N / 4 && idx < N / 2) {
        int j = (idx - N / 4) * 2 + N / 2;
        s[idx - N / 4] = y[j]; // Original atomicAdd
        y[j] = y[j] - x[j - 1];
    }
    __syncthreads();

    if (threadIdx.x < N / 2) {
        int j = threadIdx.x * 2;
        float h0 = s[threadIdx.x];
        float h1 = s[(threadIdx.x + 1) % (N / 2)];
        y[j] = h0 - h1; // Original atomicAdd
        y[j + 1] = h0 + h1; // Original atomicAdd
    }
}

extern "C" __global__ void kernel_entry(float* x, float* y, int N) {
    lifting_scheme_update(x, y, N);
}
