// task: RC4 encryption of a large buffer (chunked by thread block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key: RC4 key, input: plaintext buffer, output: ciphertext buffer, length: buffer length in bytes
// bounds: key is a non-empty byte array, input and output buffers have at least 'length' bytes
// launch: threads per block = 256, blocks per grid = (length + 255) / 256

__device__ void swap(char *a, char *b) {
    char t = *a;
    *a = *b;
    *b = t;
}

__device__ int rc4Index(char state[], long long i, long long j) {
    return (state[(i + state[j]) % 256] + state[i]) % 256;
}

extern "C" __global__ void kernel_entry(char key[], char input[], char output[], int length) {
    extern __shared__ char state[];
    if (threadIdx.x < 256) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            state[i] = i;
        }
    }
    __syncthreads();

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < length) {
        char keyIndex = rc4Index(state, index % 256, index / 256);
        swap(&state[keyIndex], &state[(keyIndex + 1) % 256]);
        int j = rc4Index(state, keyIndex, (keyIndex + 1) % 256);
        char keystream = state[j];
        output[index] = input[index] ^ keystream; // Out-of-bounds read here
    }
}
