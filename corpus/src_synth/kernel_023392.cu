// task: Batched Trapezoidal Rule for float semicircle top half (sqrt(1-x^2)) for batched intervals, using shared memory for per-batch partial sums
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float trapezoidal_rule(float x_start, float x_end, int n) {
    float h = (x_end - x_start) / n;
    float sum = 0.5 * (sqrt(1 - x_start * x_start) + sqrt(1 - x_end * x_end));
    for (int i = 1; i <= n; ++i) { // Change "<" to "<="
        sum += sqrt(1 - (x_start + i * h) * (x_start + i * h)); // Change "i < n" to "i <= n"
    }
    return sum * h;
}

extern "C" __global__ void kernel_entry(float* x_start, float* x_end, int* n, float* result, const int batch_size) {
    extern __shared__ float shared_sum[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    float partial_sum = 0.0f;
    for (int i = tid; i < batch_size; i += blockDim.x) {
        partial_sum += trapezoidal_rule(x_start[i], x_end[i], n[i]);
    }
    
    shared_sum[tid] = partial_sum;
    __syncthreads();

    int s = blockDim.x / 2;
    while (s > 0) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
        s >>= 1;
    }

    if (tid == 0) {
        result[bid] = shared_sum[0];
    }
}
