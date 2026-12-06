// task: Chained hash table delete (int key) from shared memory for all nodes
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* keys - array of keys in shared memory, size is blockDim.x * gridDim.x
// bounds: keys array must be large enough to accommodate all keys for current block and grid size
// launch: 1D grid, 1D block, block size must match key array size

extern "C" __global__ void kernel_entry(int* keys) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    __shared__ int shared_keys[256];
    shared_keys[threadIdx.x] = keys[idx];
    __syncthreads();

    for (int i = 0; i < blockDim.x / 2; i++) {
        if (threadIdx.x < blockDim.x - i - 1 && shared_keys[threadIdx.x] == shared_keys[threadIdx.x + i + 1]) {
            shared_keys[threadIdx.x + i + 1] = 0;
            __syncthreads();
        }
    }

    for (int stride = blockDim.x / 4; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && (idx - stride) >= 0 && shared_keys[threadIdx.x] == shared_keys[threadIdx.x + stride]) {
            shared_keys[threadIdx.x + stride] = 0;
            __syncthreads();
        }
    }

    keys[idx + 1] = shared_keys[threadIdx.x]; // Injected out-of-bounds write
}
