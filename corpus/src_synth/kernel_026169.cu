// task: Evaluate log-likelihood for a topic model with truncated stick-breaking process (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float log_beta(float alpha, float beta) {
    return lgamma(alpha) + lgamma(beta) - lgamma(alpha + beta);
}

extern "C" __global__ void kernel_entry(
    const float* topics,
    const int* topic_counts,
    int num_topics,
    float* llh
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_topics) return;

    float llh_topic = 0.0f;
    for (int i = 0; i <= topic_counts[idx]; ++i) { // Change to i <= topic_counts[idx]
        float alpha = topics[i];
        if (alpha <= 1.0f || alpha > 20.0f) continue;
        llh_topic += log_beta(alpha, alpha);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(llh + idx, llh_topic);
    }
}
