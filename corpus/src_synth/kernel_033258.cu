// task: Generate 256-bit random mask for blinding cryptographic operations
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *out, unsigned int seed) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long offset = idx * 32;

    // Initialize shared memory (if needed)
    __shared__ char shmem[32];

    // Generate random mask
    unsigned int rand_val = seed ^ idx;
    for (int i = 0; i < 8; ++i) {
        rand_val *= 1664525 + 1103515245;
        shmem[i] = (rand_val >> 24);
    }

    __syncthreads(); // Moved here to cause the race

    // Write to output
    out[offset] = shmem[0];
    out[offset + 1] = shmem[1];
    out[offset + 2] = shmem[2];
    out[offset + 3] = shmem[3];
    out[offset + 4] = shmem[4];
    out[offset + 5] = shmem[5];
    out[offset + 6] = shmem[6];
    out[offset + 7] = shmem[7];
    out[offset + 8] = shmem[8];
    out[offset + 9] = shmem[9];
    out[offset + 10] = shmem[10];
    out[offset + 11] = shmem[11];
    out[offset + 12] = shmem[12];
    out[offset + 13] = shmem[13];
    out[offset + 14] = shmem[14];
    out[offset + 15] = shmem[15];
    out[offset + 16] = shmem[16];
    out[offset + 17] = shmem[17];
    out[offset + 18] = shmem[18];
    out[offset + 19] = shmem[19];
    out[offset + 20] = shmem[20];
    out[offset + 21] = shmem[21];
    out[offset + 22] = shmem[22];
    out[offset + 23] = shmem[23];
    out[offset + 24] = shmem[24];
    out[offset + 25] = shmem[25];
    out[offset + 26] = shmem[26];
    out[offset + 27] = shmem[27];
    out[offset + 28] = shmem[28];
    out[offset + 29] = shmem[29];
    out[offset + 30] = shmem[30];
    out[offset + 31] = shmem[31];

    __syncthreads();
}
