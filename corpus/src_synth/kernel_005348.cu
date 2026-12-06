// task: MD5 hash, Merkle tree internal node (hash two child 128-bit hashes).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_input1: 1st input hash data (char*), size: number of elements (int)
// bounds: size is a multiple of 4, each hash is 16 bytes long
// launch: grid-stride loop, block size must be at least 256

__device__ void md5_hash(char* d_input) {
    // Placeholder for actual MD5 hash implementation
    // This function should transform the input data into an MD5 hash
    // For simplicity, we assume the hash is already computed and stored in d_input
}

extern "C" __global__ void kernel_entry(char* d_input1, char* d_output, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size / 2) return;

    // Load two 128-bit hashes from global memory
    char hash1[16];
    char hash2[16];
    memcpy(hash1, d_input1 + tid * 32, 16);
    memcpy(hash2, d_input1 + (tid * 32) + 16, 16);

    // Perform MD5 hash on the concatenated data
    md5_hash((char*)hash1); // Assuming hash1 is already an MD5 hash
    md5_hash((char*)hash2); // Assuming hash2 is already an MD5 hash

    // Remove the sync to introduce race
    // __syncthreads();

    // Store the resulting hash back to global memory
    memcpy(d_output + tid * 16, hash1, 16);
}
