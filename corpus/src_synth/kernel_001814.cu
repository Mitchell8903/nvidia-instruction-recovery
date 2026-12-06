// task: Convert half to int32 (truncation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in, int32_t* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    if (idx < n) {
        out[idx] = static_cast<int32_t>(static_cast<short>(in[idx]));
    }
}
