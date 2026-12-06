// task: 3DES CBC decrypt N blocks (IV chaining with `atomicCAS`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - pointer to input/output data buffer (char*), length - number of bytes (int), iv - initial vector (char*), key - encryption key (char*)
// bounds: data must be aligned to 16 bytes, length must be a multiple of 16, iv and key must be 16 bytes long
// launch: gridDim.x * blockDim.x >= (length + 15) / 16

__device__ __forceinline__ void des_decrypt(char* data, const char* key, int block_index) {
    // Implement DES decryption for a single block here
}

extern "C" __global__ void kernel_entry(char* data, int length, char* iv, char* key) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length / 16) {
        char local_iv[16];
        memcpy(local_iv, iv, 16);
        des_decrypt(data + idx * 16, key, idx);
        atomicCAS((unsigned int*)&data[idx * 16 - 16], *(unsigned int*)&local_iv[12], *(unsigned int*)&local_iv[12]);
    }
}
