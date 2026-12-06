// task: SHA-512 hash, intermediate W array in shared memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define SHA512_BLOCK_SIZE 128
#define W_ARRAY_SIZE (SHA512_BLOCK_SIZE / sizeof(long long))

__device__ void sha512_intermediate_w_array(char* input, long long* w) {
    for (long long i = 0; i < W_ARRAY_SIZE; ++i) {
        long long index = i * sizeof(long long);
        if (index < SHA512_BLOCK_SIZE) {
            w[i] = ((long long)((unsigned char*)input)[index]) |
                   ((long long)((unsigned char*)input)[index + 1] << 8) |
                   ((long long)((unsigned char*)input)[index + 2] << 16) |
                   ((long long)((unsigned char*)input)[index + 3] << 24) |
                   ((long long)((unsigned char*)input)[index + 4] << 32) |
                   ((long long)((unsigned char*)input)[index + 5] << 40) |
                   ((long long)((unsigned char*)input)[index + 6] << 48) |
                   ((long long)((unsigned char*)input)[index + 7] << 56);
        } else {
            w[i] = 0;
        }
    }
}

extern "C" __global__ void kernel_entry(char* input, long long* w) {
    int tid = threadIdx.x;
    sha512_intermediate_w_array(input, w + tid * W_ARRAY_SIZE);
}
