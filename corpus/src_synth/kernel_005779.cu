// task: RC4 KSA and PRGA for N streams (cooperative group, shared key)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key: shared key of length lenKey; out: output buffer of size lenOut; N: number of streams
// bounds: 1 <= lenKey <= 256; lenOut >= N; N > 0
// launch: grid-stride loop, cooperative group

__device__ void swap(char* a, char* b) {
    char temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(const char* key, char* out, int lenKey, int N) {
    extern __shared__ char shared[];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    // Initialize S-box
    for (int i = 0; i < lenKey; ++i) {
        shared[i] = key[i];
    }
    for (int i = lenKey; i < 256; ++i) {
        shared[i] = i;
    }

    __syncthreads();

    // KSA
    int j = 0;
    for (int i = 0; i < 256; ++i) {
        j = (j + shared[i] + idx % lenKey) % 256;
        swap(&shared[i], &shared[j]);
    }

    __syncthreads();

    // PRGA
    int k = 0, s = 0;
    char keystream;
    for (; idx < N; idx += stride) {
        k = (k + 1) % 256;
        j = (j + shared[k]) % 256;
        swap(&shared[k], &shared[j]);
        s = (shared[k] + shared[j]) % 256;
        keystream = shared[s];
        out[idx + 1] = keystream; // Out-of-bounds write
    }
}
