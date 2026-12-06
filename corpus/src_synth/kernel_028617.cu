// task: Batched element-wise addition of float tensors
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, const float* a, const float* b, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // Removed __syncthreads()
        out[tid] = a[tid] + b[tid];
        // __syncthreads() was here
    }
}
