// task: Bidiagonalization step: apply elementary reflector from left (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_in - input vector data on device
//         d_out - output vector data on device
//         n - size of vectors
// bounds: n > 0, d_in and d_out must be allocated and accessible by the kernel
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* d_in, float* d_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Apply elementary reflector from left to element at index idx
    __shared__ float s_v[256];
    if (threadIdx.x < 2) {
        s_v[threadIdx.x] = d_in[idx + blockIdx.x * blockDim.x];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        d_out[idx] = s_v[0];
    } else if (threadIdx.x == 1) {
        d_out[idx] = s_v[1];
    }
}
