// task: Cuckoo hashing (2-way) insert (int key, int val) with a small ORAM (Oblivious RAM) layer
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - integer key to insert; val - value associated with the key; oram_base - base address of ORAM memory; oram_size - size of ORAM memory in bytes
// bounds: key and val are within int range; oram_base is aligned to 4-byte boundary; oram_size is a multiple of 32 bytes
// launch: grid stride loop; one block per bucket; number of blocks equals number of buckets

__device__ __forceinline__
int hash1(int key) {
    return (key * 17) % blockDim.x;
}

__device__ __forceinline__
int hash2(int key) {
    return (key * 31) % blockDim.x;
}

extern "C" __global__ void kernel_entry(int key, int val, char* oram_base, long long oram_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int bucket_size = 2;
    
    if (idx >= oram_size / 32) return; // Bounds check
    
    __shared__ char shared_oram[1024];
    for (int i = threadIdx.x; i < oram_size / 32; i += blockDim.x) {
        shared_oram[i] = *(oram_base + i * 32);
    }
    __syncthreads();
    
    bool inserted = false;
    int attempts = 0;
    while (!inserted && attempts < bucket_size) {
        int h1 = hash1(key);
        int h2 = hash2(key);
        
        if ((*(char*)&shared_oram[h1 * 4] == '\0') || (*(int*)&shared_oram[h1 * 4] != key)) {
            *(int*)&shared_oram[h1 * 4] = key;
            *(int*)&shared_oram[h1 * 4 + 4] = val;
            inserted = true;
        } else if ((*(char*)&shared_oram[h2 * 4] == '\0') || (*(int*)&shared_oram[h2 * 4] != key)) {
            *(int*)&shared_oram[h2 * 4] = key;
            *(int*)&shared_oram[h2 * 4 + 4] = val;
            inserted = true;
        }
        
        attempts++;
    }
    
    for (int i = threadIdx.x; i < oram_size / 32; i += blockDim.x) {
        *(oram_base + i * 32) = shared_oram[i];
    }
}
