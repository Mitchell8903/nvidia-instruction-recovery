// task: FEM global assembly with atomic additions (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ u,
    const float* __restrict__ v,
    float* __restrict__ A,
    int N, int M, int K) {

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * K) return;

    float sum = 0.0f;
    for (int j = 0; j < M; ++j) {
        const long long u_idx = idx * M + j;
        const long long v_idx = j * K;
        for (int k = 0; k < K; ++k) {
            sum += u[u_idx] * v[v_idx + k];
        }
    }

    // Removed __syncthreads()
    atomicAdd(&A[idx], sum); // Potential WAR data race here
}
