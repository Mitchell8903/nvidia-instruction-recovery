// task: Hash table (int key, int val) for frequency counting of elements in a large array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys - input array of integers
// bounds: N is the size of keys array
// launch: Grid stride loop with grid size equal to number of blocks, block size 1 thread per element

extern "C" __global__ void kernel_entry(const int* keys, int* counts, int N) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id >= N) return;

    __shared__ int shared_counts[256];
    if (threadIdx.x < 256) {
        shared_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    int key = keys[global_id];
    if (key % 2 == 0) {
        __syncthreads();
    }
    atomicAdd(&counts[key % 256], 1);
}
