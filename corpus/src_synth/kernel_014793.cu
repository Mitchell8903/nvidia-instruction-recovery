// task: Generate uniform float numbers (Xorshift32) and fuse with a ReLU activation (max(0, rand)).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ uint xorshift32(uint *state) {
    uint x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

__device__ float relu(float x) {
    return max(0.0f, x);
}

extern "C" __global__ void kernel_entry(uint *states, float *output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint state = xorshift32(&states[idx]);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[idx] = relu(float(state));
    }
}
