// task: Softmax over action probabilities (float, warp-level reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float warp_reduce(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* logits, float* output, int num_actions) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long global_idx = (long long)bid * blockDim.x + tid;

    if (global_idx >= num_actions) {
        return;
    }

    float max_logit = -1e9f;
    for (int i = 0; i < num_actions; ++i) {
        float logit = logits[global_idx];
        if (logit > max_logit) {
            max_logit = logit;
        }
    }

    __syncthreads();

    float exp_sum = 0.0f;
    for (int i = 0; i < num_actions; ++i) {
        float exp_val = exp(logits[global_idx] - max_logit);
        exp_sum += exp_val;
    }
    output[global_idx + 1] = exp(logits[global_idx] - max_logit) / exp_sum; // OOB write here

    __syncthreads();
}
