// task: General: Count elements matching a predicate across a grid (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_in: input data array, n: number of elements, pred_val: predicate value to match
// bounds: 0 <= i < n for valid access to d_in
// launch: grid-stride loop with blockDim.x = 128 and gridDim.x determined by ceil(n / blockDim.x)
extern "C" __global__ void kernel_entry(float* d_in, int n, float pred_val, int* d_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ int s_count[128];
    s_count[threadIdx.x] = 0;

    if (d_in[idx] == pred_val) {
        atomicAdd(&s_count[0], 1);
    }

    __syncthreads();

    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_count[threadIdx.x] += s_count[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(d_count, s_count[0]);
    }
}
