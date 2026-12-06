// task: Double hashing insert (int key, int val) with warp-level probe sequence generation
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int num_keys) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;

    for (int i = tid; i < num_keys; i += bdimx * gridDim.x) {
        int key = keys[i];
        int val = vals[i];

        // Double hashing
        int index1 = key % num_keys;
        int index2 = 1 + (key % (num_keys - 1));

        for (int j = 0; j < num_keys; ++j) {
            int idx = (index1 + j * index2) % num_keys;

            if (keys[idx] == -1) {
                keys[idx] = key;
                vals[idx] = val;
                break;
            }
        }

        // Introduce barrier divergence
        if (tid < 32) { __syncthreads(); }  // Only the first half of the block waits at the barrier
    }
}
