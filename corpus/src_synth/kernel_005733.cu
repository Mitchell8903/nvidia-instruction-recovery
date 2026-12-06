// task: DES decrypt N blocks (CTR mode, `uint64_t` counters)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in: input plaintext blocks (char*), data_out: output ciphertext blocks (char*), key: encryption key (char*), iv: initialization vector (char*), counter_size: size of counter block (int)
// bounds: gridDim.x * blockDim.x >= N, N is the number of 64-byte blocks to decrypt
// launch: one thread per byte within each 64-byte block

extern "C" __global__ void kernel_entry(char* data_in, char* data_out, char* key, char* iv, int counter_size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < counter_size) {
        // Copy IV to shared memory
        __shared__ char s_iv[64];
        s_iv[tid] = iv[tid];
        __syncthreads();
        
        // Decrypt byte - introduce WAW data race by removing the conditional check and making all threads write to the same address
        data_out[0] = data_in[tid] ^ key[tid];
    }
}
