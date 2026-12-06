// task: Generate random float numbers using XORWOW algorithm.
// injection_type: waw_data_race

#include <cuda_runtime.h>

static __device__ unsigned xorwow(unsigned *state) {
    unsigned x = state[0] += 0x9e3779b9;
    x ^= (x << 13);
    x ^= (x >> 17);
    return x ^ (x << 5);
}

extern "C" __global__ void kernel_entry(unsigned *state, float *output) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (long long i = idx; i < state[3]; i += gridDim.x * blockDim.x) {
        unsigned x = xorwow(state);
        output[i] = __int_as_float(x & 0x7fffffffU); // Removed atomic operation
    }
}
