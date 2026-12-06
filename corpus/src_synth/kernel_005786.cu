// task: RC4 KSA and PRGA for N streams (batched, out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key[]: input key array, len: length of key, state_out[...]: output keystream states, num_streams: number of streams
// bounds: key_len > 0, num_streams > 0
// launch: grid stride loop, one block per stream

__device__ __forceinline__
void swap(unsigned char& a, unsigned char& b) {
    unsigned char temp = a;
    a = b;
    b = temp;
}

__device__ __forceinline__
unsigned char RC4_KSA(unsigned char* state, const unsigned char* key, int key_len) {
    for (int i = 0; i < 256; ++i) {
        state[i] = i;
    }
    unsigned char j = 0;
    for (int i = 0; i < 256; ++i) {
        j = (j + state[i] + key[i % key_len]) & 0xFF;
        swap(state[i], state[j]);
    }
    return state[0];
}

__device__ __forceinline__
unsigned char RC4_PRGA(unsigned char* state, int i) {
    unsigned char j = state[i] + state[state[i]];
    swap(state[i], state[j]);
    return state[(i + state[j]) & 0xFF];
}

extern "C" __global__ void kernel_entry(const unsigned char* key, int key_len, unsigned char* state_out, int num_streams) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_streams) {
        unsigned char* state = &state_out[tid * 256];
        __syncthreads(); // Remove this
        RC4_KSA(state, key, key_len);
    }
}
