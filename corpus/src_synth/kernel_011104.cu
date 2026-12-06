// task: Hash join probe phase for int32 keys, outputting matched row pairs.
// injection_type: safe

#include <cuda_runtime.h>

// args:   key1 - input keys (char4)
//         key2 - lookup keys (char4)
//         val1 - input values (int4)
//         val2 - output values (int4)
//         n    - number of input keys
// bounds: key1, key2 are aligned on 32-bit boundaries
// launch: gridDim.x * blockDim.x >= n

__device__ int hash(int key) {
    return ((key >> 5) ^ (key >> 9)) & 0x7FFFFFFF;
}

extern "C" __global__ void kernel_entry(char4* key1, char4* key2, int4* val1, int4* val2, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int32_t k1 = *reinterpret_cast<int32_t*>(&key1[tid].x);
    int32_t h = hash(k1);

    // Assuming the lookup table is shared memory or global memory and large enough
    __shared__ int4 shared_val[1024];
    int4* shared_key = reinterpret_cast<int4*>(shared_val + 512); // Assuming each key occupies 32 bits

    if (tid < n) {
        shared_key[h] = *reinterpret_cast<int4*>(&key2[tid].x);
    }
    __syncthreads();

    for (int i = 0; i < blockDim.x; ++i) {
        int4 k2 = shared_key[i];
        int32_t h2 = hash(k2.x);
        if (h == h2 && k1 == *reinterpret_cast<int32_t*>(&k2.x)) {
            val2[tid] = val1[tid];
            break;
        }
    }
}
