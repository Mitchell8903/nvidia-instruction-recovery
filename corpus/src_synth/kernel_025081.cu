// task: GMM-EM: M-step: Update mixing coefficients (priors) using sum of responsibilities
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p: mixing coefficients [output], resp: responsibilities, N: number of points, K: number of clusters, num_threads_per_block: number of threads per block
// bounds: 0 <= i < N, 0 <= j < K, 0 <= p[j] <= 1, sum(p) = 1
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* p, const float* resp, int N, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float sum_resp = 0.0f;
        for (int j = 0; j < K; ++j) {
            sum_resp += resp[idx * K + j];
        }
        p[idx] = sum_resp / N; // Removed the atomicAdd
    }
}
