// task: Vector max reduction using cooperative groups (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    __shared__ float s_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i <= n) {  // Injected out-of-bounds write vulnerability
        s_data[tid] = input[i];
    } else {
        s_data[tid] = -__FLT_MAX__;
    }
    __syncthreads();

    // Reduce in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = max(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        output[blockIdx.x] = s_data[0];
    }
}
