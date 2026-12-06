// task: Aggregate JtJ and JtE terms from multiple warps (float, cooperative groups).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - input array of floats, b - output array of floats, n - number of elements in a and b
// bounds: n must be divisible by 32 (warpsize)
// launch: 1 block per warp

extern "C" __global__ void kernel_entry(float* a, float* b, int n) {
    const unsigned int tid = threadIdx.x;
    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return; // Bounds check

    float sum_JtJ = 0.0f;
    float sum_JtE = 0.0f;

    for (int i = gid; i < n + 1; i += blockDim.x * gridDim.x) { // Shifted read index by +1
        // Aggregate JtJ and JtE terms
        sum_JtJ += a[i] * a[i];
        sum_JtE += a[i] * b[i];
    }

    __shared__ float s_sum_JtJ[32];
    __shared__ float s_sum_JtE[32];

    s_sum_JtJ[tid] = sum_JtJ;
    s_sum_JtE[tid] = sum_JtE;

    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum_JtJ[tid] += s_sum_JtJ[tid + s];
            s_sum_JtE[tid] += s_sum_JtE[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(b, s_sum_JtE[0]);
        b[n - 1] = s_sum_JtJ[0]; // Store JtJ result at the end of array
    }
}
