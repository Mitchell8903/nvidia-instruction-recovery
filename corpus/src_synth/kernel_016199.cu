// task: Apply random walk to agent position (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos - pointer to agent positions [in/out], n - number of agents [in]
// bounds: n > 0, pos[i] is a valid float pointer for all i in [0, n)
// launch: min_blocks = ceil(n / blockDim.x), max_threads_per_block = any

__device__ float random_walk(float x) {
    return x + __sinf(x * 123.456f); // Simple random walk using sine function
}

extern "C" __global__ void kernel_entry(float* pos, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        pos[idx] = random_walk(pos[idx]);
    }
}
