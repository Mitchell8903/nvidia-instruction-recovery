// task: RC4 stream generation (high throughput, warp-level PRGA)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* state, int keylen, char* keystream, long long bytes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long offset = (long long)idx;

    __shared__ char shared_state[256];
    if (threadIdx.x < 256) {
        shared_state[threadIdx.x] = state[threadIdx.x];
    }
    __syncthreads();

    for (long long i = 0; i <= bytes / 32; ++i) { // One past the end
        int j = (shared_state[i % 256] + offset % keylen) & 0xFF;
        char temp = shared_state[i % 256];
        shared_state[i % 256] = shared_state[j];
        shared_state[j] = temp;

        if (threadIdx.x < bytes % 32) {
            keystream[offset * 32 + threadIdx.x] = shared_state[(offset * 32 + threadIdx.x) % 256];
        }
        __syncthreads();
    }

    if (threadIdx.x < bytes % 32) {
        keystream[bytes - bytes % 32 + threadIdx.x] = shared_state[(bytes - bytes % 256 + threadIdx.x) % 256];
    }
}
