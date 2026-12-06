// task: Convert probabilities to logarithmic scale (float, log, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   prob_ptr - pointer to input probabilities (float), log_prob_ptr - pointer to output log-probabilities (float), n - number of elements
// bounds: prob_ptr and log_prob_ptr must be valid pointers for at least [n] elements. 0 <= prob[i] <= 1.0 for all i.
// launch: Grid-stride loop over n elements. Each thread handles one element.

__device__ float safe_log(float x) {
    return (x > 0) ? logf(x) : -INFINITY;
}

extern "C" __global__ void kernel_entry(const float* prob_ptr, float* log_prob_ptr, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    if (threadIdx.x < 128) { // Introduce barrier divergence
        __syncthreads();
    }

    log_prob_ptr[idx] = safe_log(prob_ptr[idx]);
}
