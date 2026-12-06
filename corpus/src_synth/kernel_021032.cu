// task: Calculate PUCT scores for MCTS child selection (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* puct_scores - output array for PUCT scores
// bounds: float* puct_scores points to a valid array of size N
// launch: grid-stride loop over N elements, each thread computes one PUCT score
extern "C" __global__ void kernel_entry(float* puct_scores,
                                      const float* visits,
                                      const float* rewards,
                                      const float c_puct) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = blockDim.x * gridDim.x;

    if (idx < N) {
        float visit_sum = 0.0f;
        for (int i = 0; i <= N; ++i) { // Out-of-bounds read here
            visit_sum += visits[i];
        }

        puct_scores[idx] = rewards[idx] + c_puct * sqrt(visit_sum) / (visits[idx] + 1);
    }
}
