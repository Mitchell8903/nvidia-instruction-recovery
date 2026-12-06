// task: Reduction for sum of squares of float array, accumulating into double for precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input float array, n: number of elements
// bounds: n > 0
// launch: grid stride loop required

extern "C" __global__ void kernel_entry(float* data, double* result, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockDim.x * bid + tid;

    double sum = 0.0;

    for (int i = gid; i <= n; i += blockDim.x * gridDim.x) { // Change '<' to '<='
        sum += data[i] * data[i];
    }

    __shared__ double shared_sum[256];
    int smem_index = tid;
    shared_sum[smem_index] = sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (smem_index < s) {
            shared_sum[smem_index] += shared_sum[smem_index + s];
        }
    }

    __syncthreads();

    if (tid == 0) {
        result[bid] = shared_sum[0];
    }
}
