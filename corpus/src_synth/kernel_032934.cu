// task: Convert probabilities to logarithmic scale (double, log, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p: input probabilities, n: number of elements
// bounds: 0 <= i < n, 0 <= p[i] <= 1.0
// launch: grid-stride loop, linear memory access

extern "C" __global__ void kernel_entry(double* p, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double log_p = p[idx] == 0.0 ? -1e308 : log(p[idx]);
    // Removed __syncthreads()
    p[idx] = log_p;
}
