// task: Fused check and flip for a single double face with atomic updates
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in: input array of doubles, d_out: output array of doubles, n: number of elements, threshold: double threshold value
// bounds: 0 <= n < INT_MAX
// launch: grid stride loop with dynamic parallelism

extern "C" __global__ void kernel_entry(double* d_in, double* d_out, int n, double threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    double value = d_in[idx];
    if (value < threshold) {
        d_out[idx] = -value;
    } else {
        d_out[idx] = value;
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
}
