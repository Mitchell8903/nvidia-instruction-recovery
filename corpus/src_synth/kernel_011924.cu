// task: Hash table (int key, int val) using a custom hash function that incorporates thread index
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys: input array of integer keys
// bounds: keys is at least as large as the grid size
// launch: grid size determines the number of keys to process
extern "C" __global__ void kernel_entry(int* keys, int* vals) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int key = keys[tid];
    const int hash = (key * 13 + tid) % 256; // Simple custom hash function

    extern __shared__ int shared_vals[];
    if (tid < 256) {
        shared_vals[tid] = vals[key % 256];
    }
    __syncthreads();

    if (hash < 256 && key == tid) {
        if (threadIdx.x < 128) { __syncthreads(); } // Injected barrier-divergence bug
        vals[hash] = shared_vals[tid];
    }
}
