// task: Calculate overlap matrix S block with cooperative groups for parallel reduction.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_S, const float* d_A, const float* d_B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    int group_size = 32;
    int lane_id = threadIdx.x % group_size;
    __shared__ float s_S[32];

    // Initialize shared memory
    for (int j = 0; j < group_size; ++j) {
        s_S[j] = 0.0f;
    }
    __syncthreads();

    // Compute partial sums in shared memory
    if (i < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += d_A[i * N + k] * d_B[k * N + i];
        }
        s_S[lane_id] = sum;
    }

    // Reduce partial sums in shared memory
    for (int stride = group_size / 2; stride > 0; stride /= 2) {
        if (lane_id < stride) {
            s_S[lane_id] += s_S[lane_id + stride];
        }
    }

    __syncthreads(); // Missing synchronization barrier

    // Write result to global memory
    if (lane_id == 0) {
        d_S[blockIdx.x * blockDim.x] = s_S[0];
    }
}
