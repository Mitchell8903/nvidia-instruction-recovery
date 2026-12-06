// task: Generate uniform float numbers (Xorshift32) with global memory state array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define STATE_SIZE 1024

__device__ unsigned int xorshift32(unsigned int *state, const long long tid) {
    __shared__ unsigned int s_state[STATE_SIZE];
    if (tid < STATE_SIZE) {
        s_state[tid] = state[tid];
    }
    __syncthreads();

    unsigned int x = s_state[tid];
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s_state[tid] = x;
    __syncthreads();

    return s_state[tid];
}

extern "C" __global__ void kernel_entry(unsigned int *state, float *output, const long long num_elements) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elements) {
        unsigned int state_val = xorshift32(state, tid % STATE_SIZE);
        if (threadIdx.x % 2 == 0) { // Divergent branch
            __syncthreads();
        }
        output[tid] = __int_as_float(state_val);
    }
}
