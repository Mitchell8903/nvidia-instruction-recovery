// task: Compute gradient of bias vector by summing error along dimension (float32).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   err - input errors with shape [batch_size], float32
// bounds: batch_size > 0
// launch: gridDim.x * blockDim.x >= batch_size

extern "C" __global__ void kernel_entry(float* err, int batch_size, float* grad_bias) {
    int tid = threadIdx.x;
    long long idx = (long long)tid + blockIdx.x * blockDim.x;

    // bounds check
    if (idx >= batch_size) return;

    extern __shared__ float s_err[];
    s_err[tid] = err[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_err[tid] += s_err[tid + s]; // oob write here
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(grad_bias, s_err[0]);
    }
}
