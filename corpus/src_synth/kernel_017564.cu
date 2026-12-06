// task: Compute the generalized inverse of N 6xN Jacobians for redundancy (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* jacobians, float* inverses, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                long long idx1 = static_cast<long long>(i * 6 + j) * N + k;
                long long idx2 = static_cast<long long>(j * 6 + i) * N + k;
                sum += jacobians[idx1] * jacobians[idx2];
            }
            // Removed __syncthreads()
            if (threadIdx.x == 0 && blockIdx.x == 0) {
                inverses[i * 6 + j] = sum;
            }
        }
    }
}
