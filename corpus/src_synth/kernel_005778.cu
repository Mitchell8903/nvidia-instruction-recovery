// task: RC4 KSA (Key-Scheduling Algorithm) initialization for N keys (warp-level)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* state, const char* key, int key_length, int N) {
    extern __shared__ char s[];
    
    // Initialize shared memory
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        s[threadIdx.x] = static_cast<char>(idx);
    }
    __syncthreads();

    if (key_length == 0) {
        key_length = N;
    }

    // KSA initialization
    long long i = 0, j = 0;
    for (; i < N; ++i) {
        j = (j + s[i] + key[i % key_length]) % N;
        char tmp = s[i];
        s[i] = s[j];
        s[j] = tmp;
    }

    // Write back to global memory
    if (idx < N) {
        state[idx] = s[idx];
    }
}
