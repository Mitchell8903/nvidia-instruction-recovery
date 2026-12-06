// task: 3DES ECB encrypt N blocks (shared key schedules for K1, K2, K3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input/output block buffer, size: number of blocks, key: 3DES key schedule (8 rounds per key)
// bounds: size must be a multiple of 3, key schedule must be precomputed
// launch: grid stride loop over blocks, each thread handles one block

extern "C" __global__ void kernel_entry(char* data, int size, char* key) {
    extern __shared__ char shared_data[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) return;

    // Load input block into shared memory
    shared_data[threadIdx.x] = data[index];
    __syncthreads();

    // Perform 3DES ECB encryption
    char round_key[8];
    for (int round = 0; round < 24; ++round) {
        int key_index = round / 8;
        round_key[round % 8] = key[key_index * 8 + (round / 8)];
        shared_data[threadIdx.x] = round_key[round % 8]; // WAW race
    }

    // Store output block back to global memory
    data[index] = shared_data[threadIdx.x];
}
