// task: 1D Lifting Scheme DWT predict step (Db2.4, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[]       - input array of floats
// bounds: x[i]    - valid for 0 <= i < N
// launch: blockDim.x = 32, gridDim.x = (N + 31) / 32

extern "C" __global__ void kernel_entry(float* x, long long N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float s_x[32];
    s_x[threadIdx.x] = x[idx];

    if (threadIdx.x < 16) {
        s_x[threadIdx.x] += s_x[threadIdx.x + 16];
        s_x[threadIdx.x + 8] -= s_x[threadIdx.x];
        s_x[threadIdx.x] += s_x[threadIdx.x + 8];
        s_x[threadIdx.x + 4] -= s_x[threadIdx.x];
        s_x[threadIdx.x] += s_x[threadIdx.x + 4];
        s_x[threadIdx.x + 2] -= s_x[threadIdx.x];
        s_x[threadIdx.x] += s_x[threadIdx.x + 2];
        s_x[threadIdx.x + 1] -= s_x[threadIdx.x];
    }
    // Removed __syncthreads() here to introduce WAR race
    x[idx] = s_x[threadIdx.x];
}
