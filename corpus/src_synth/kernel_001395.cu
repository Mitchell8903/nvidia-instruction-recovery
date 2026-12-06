// task: Compute gradient of element-wise addition (dC = d_out) for float32.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_out, float* d_in1, float* d_in2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_in1[256];
    __shared__ float shared_in2[256];

    int tid = threadIdx.x;
    shared_in1[tid] = d_in1[idx];
    shared_in2[tid] = d_in2[idx];
    __syncthreads();

    d_out[idx] = 1.0f * shared_in1[tid] + 1.0f * shared_in2[tid];
}
