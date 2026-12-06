// task: RC4 encryption for N streams (thread-per-stream, shared key)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   char* key - RC4 key, int key_len - length of the key, char* plaintext - input plaintext, char* ciphertext - output ciphertext, int N - number of streams, int stream_id - thread ID within a block
// bounds: key_len > 0, plaintext and ciphertext are at least N * 256 bytes, 0 <= stream_id < N
// launch: grid-stride loop with blockIdx.x = stream_id

__device__ void swap(char& a, char& b) {
    char temp = a;
    a = b;
    b = temp;
}

__device__ void rc4_init(char* s, const char* key, int key_len) {
    for (int i = 0; i < 256; ++i) {
        s[i] = i;
    }
    int j = 0;
    for (int i = 0; i < 256; ++i) {
        j = (j + s[i] + key[i % key_len]) % 256;
        swap(s[i], s[j]);
    }
}

__device__ char rc4_next(char* s, int& i, int& j) {
    i = (i + 1) % 256;
    j = (j + s[i]) % 256;
    swap(s[i], s[j]);
    return s[(s[i] + s[j]) % 256];
}

extern "C" __global__ void kernel_entry(char* key, int key_len, char* plaintext, char* ciphertext, int N, int stream_id) {
    __shared__ char shared_s[256];

    if (threadIdx.x == 0) {
        rc4_init(shared_s, key, key_len);
    }

    // Remove the sync here
    // __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = 0, j = 0;

    while (idx < 256) {
        char keystream = rc4_next(shared_s, i, j);
        if (idx < N * 256) {
            ciphertext[idx] = plaintext[idx] ^ keystream;
        }
        idx += gridDim.x * blockDim.x;
    }
}
