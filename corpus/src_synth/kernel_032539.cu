// task: Scoring function parameter lookup (float, constant memory)
// injection_type: divergent_thread

// args:   float scores[], const int score_count, const float* params
// bounds: score_count >= 1
// launch: block_size x grid_size

extern "C" __global__ void kernel_entry(float scores[], const int score_count, const float* params) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < score_count) {
        float param = params[idx];
        if (threadIdx.x % 2 == 0) {
            scores[idx] = max(scores[idx], param);
        }
        __syncthreads(); // This barrier is divergent
    }
}
