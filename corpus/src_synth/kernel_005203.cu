// task: SHA-256 hash, Merkle tree internal node (hash two child 256-bit hashes).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* child1, // SHA-256 hash of left child
    const unsigned char* child2, // SHA-256 hash of right child
    unsigned char* result      // Output: combined hash
) {
    // Ensure grid-stride loop for safety with varying block sizes
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (idx < 32) guard to cause uncoordinated writes
    result[idx] = child1[idx] ^ child2[idx];
}
