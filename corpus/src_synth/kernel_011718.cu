// task: Quadratic probing concurrent insert (int key, int val) with atomicCAS for slot
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys[0:N] - input keys, vals[0:N] - input values, slots[0:N] - output slots
// bounds: N > 0, 0 <= key < slot_size, 0 <= slot_size % 2 == 0, 0 <= idx < slot_size
// launch: grid stride loop, each thread inserts a single (key, val) pair

__device__ int quadratic_probing(int *slots, int *keys, int *vals, long long idx, int slot_size) {
    int key = keys[idx];
    int val = vals[idx];
    int hash = key % slot_size;
    int step = 1;
    for (int i = 0; i < slot_size; ++i) {
        if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence
        int offset = (hash + step * step) % slot_size;
        if (atomicCAS(&slots[offset], 0, key) == 0) {
            slots[offset] = val;
            return 1;
        }
        step++;
    }
    return 0;
}

extern "C" __global__ void kernel_entry(int *keys, int *vals, int *slots, long long N, int slot_size) {
    for (long long idx = blockIdx.x * blockDim.x + threadIdx.x; idx < N; idx += blockDim.x * gridDim.x) {
        quadratic_probing(slots, keys, vals, idx, slot_size);
    }
}
