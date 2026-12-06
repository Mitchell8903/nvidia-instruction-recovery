// task: RC4 stream generation for N streams (thread-per-stream, shared key)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int *key - RC4 key, int *output - output buffer, int n - number of streams
// bounds: key is non-null and has at least 256 elements, output is non-null and can hold at least n*256 bytes, n > 0
// launch: one thread per stream

__device__ void swap(int &a, int &b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(const int *key, int *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int keylen = 256;
    int S[256];
    for (int i = 0; i < keylen; ++i) {
        S[i] = i;
    }
    for (int i = 0, j = 0; i < keylen; ++i) {
        j = (j + S[i] + key[i % keylen]) % keylen;
        swap(S[i], S[j]);
    }

    int i = 0, j = 0;
    for (int k = 0; k < keylen; ++k) {
        i = (i + 1) % keylen;
        j = (j + S[i]) % keylen;
        swap(S[i], S[j]);
        output[idx * keylen + k] = S[(S[i] + S[j]) % keylen]; // WAW race here
    }
}
