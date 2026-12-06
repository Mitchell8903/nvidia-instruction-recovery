// task: Compute maximum absolute value in a float vector
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to the input vector, n: number of elements in the vector
// bounds: n > 0
// launch: grid-stride loop with block size of at least 1

__device__ float max_abs(float a, float b) {
    return fmaxf(fabsf(a), fabsf(b));
}

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float max_val = 0.0f;
    for (int i = idx; i <= n; i += blockDim.x * gridDim.x) { // Change to i <= n
        max_val = max_abs(max_val, input[i]); // Change to input[i]
    }

    __shared__ float shared_max[128];
    int s_idx = threadIdx.x;
    shared_max[s_idx] = max_val;
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (s_idx < stride) {
            shared_max[s_idx] = max_abs(shared_max[s_idx], shared_max[s_idx + stride]);
        }
        __syncthreads();
    }

    if (s_idx == 0) {
        output[blockIdx.x] = shared_max[0];
    }
}
