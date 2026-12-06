// task: Evaluate 3D integral using Sobol sequence generation (QMC), per-thread state, and writing per-block sums to global memory, using `__popc` for direction numbers.
// injection_type: safe

#include <cuda_runtime.h>

// args:   n: number of points, x: input data, y: output data
// bounds: 0 <= n < 1024 * 1024, x is valid for all threads in the block
// launch: 1D block with at least n/32 threads

extern "C" __global__ void kernel_entry(int n, const float* x, float* y) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    long long index = tid;
    float sum = 0.0f;

    for (int i = 0; i < 32; ++i) {
        int direction = __popc(index);
        sum += x[direction] * (direction % 2 ? 1 : -1);
        index += blockDim.x;
    }

    __shared__ float s_sum[32];
    s_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(y + blockIdx.x, s_sum[0]);
    }
}
