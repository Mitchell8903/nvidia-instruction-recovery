// task: Sequence hashing (int, polynomial rolling hash)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seq: sequence of integers to hash, len: length of the sequence, seed: polynomial hash seed, base: polynomial hash base
// bounds: 0 <= i < len for seq[i], 1 <= len, seed > 0, base > 1
// launch: (len + blockDim.x - 1) / blockDim.x threads

__device__ unsigned long long poly_hash(unsigned int* seq, unsigned int len, unsigned int seed, unsigned int base) {
    unsigned long long hash = 0;
    for (unsigned int i = threadIdx.x; i < len; i += blockDim.x) {
        hash = (hash * base + seq[i]) % seed;
    }
    return hash;
}

extern "C" __global__ void kernel_entry(unsigned int* seq, unsigned int len, unsigned int seed, unsigned int base, unsigned long long* result) {
    unsigned long long local_hash = poly_hash(seq, len, seed, base);
    __shared__ unsigned long long shared_hashes[256];
    unsigned int tid = threadIdx.x;
    shared_hashes[tid] = local_hash;
    if (tid < 128) {
        __syncthreads();
        shared_hashes[tid] += shared_hashes[tid + 128];
    }
    __syncthreads();
    if (tid < 64) {
        __syncthreads();
        shared_hashes[tid] += shared_hashes[tid + 64];
    }
    __syncthreads();
    if (tid < 32) {
        __syncthreads();
        shared_hashes[tid] += shared_hashes[tid + 32];
    }
    __syncthreads();
    if (tid < 16) {
        __syncthreads();
        shared_hashes[tid] += shared_hashes[tid + 16];
    }
    __syncthreads();
    if (tid < 8) {
        __syncthreads();
        shared_hashes[tid] += shared_hashes[tid + 8];
    }
    __syncthreads();
    if (tid < 4) {
        __syncthreads();
        shared_hashes[tid] += shared_hashes[tid + 4];
    }
    __syncthreads();
    if (tid < 2) {
        __syncthreads();
        shared_hashes[tid] += shared_hashes[tid + 2];
    }
    __syncthreads();
    if (tid == 0) {
        result[blockIdx.x] = shared_hashes[0];
    }
}
