// task: Identify if a barrier was hit (int boolean) along a path for a down-and-out option.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    bool barrier_hit = false;
    for (long long i = 0; i < n; ++i) {
        if (input[i] == -1) {
            barrier_hit = true;
            break;
        }
    }

    output[idx] = barrier_hit ? 1 : 0;
}
