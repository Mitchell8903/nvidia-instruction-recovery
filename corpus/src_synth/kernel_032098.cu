// task: Compute the average acceleration of vehicles on highway segments (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   accel[]: input array of accelerations
// bounds: N >= 1, stride >= 1
// launch: gridDim.x * blockDim.x == N / stride + (N % stride != 0)
extern "C" __global__ void kernel_entry(float* accel, float* avg_accel, int N, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float shared_sum[128];
    shared_sum[threadIdx.x] = 0.0f;
    // Removed __syncthreads() here to introduce WAR data race

    for (long long i = idx; i < N; i += gridDim.x * blockDim.x * stride) {
        shared_sum[threadIdx.x] += accel[i];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(avg_accel, shared_sum[0]);
    }
}
