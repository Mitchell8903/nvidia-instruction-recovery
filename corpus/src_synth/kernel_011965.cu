// task: Union of two unsorted char (int8) arrays using a small shared memory hash table.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a: input array 1, b: input array 2, c: output array, size_a: size of input array 1, size_b: size of input array 2, size_c: size of output array
// bounds: 0 <= a[i], b[i] < 256 for all i; size_a + size_b <= size_c
// launch: grid stride loop with block size (32, 1, 1)

__device__ bool insert_shared(char* shared_table, int idx) {
    while (true) {
        if (shared_table[idx] == -1) {
            shared_table[idx] = idx;
            return true;
        }
        idx = __ldg(&shared_table[idx]);
    }
}

extern "C" __global__ void kernel_entry(char* a, char* b, char* c, int size_a, int size_b, int size_c) {
    __shared__ char shared_table[256];
    for (int i = threadIdx.x; i < 256; ++i) {
        shared_table[i] = -1;
    }
    __syncthreads();

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < size_a) {
        if (insert_shared(shared_table, a[idx])) {
            c[shared_table[a[idx]]] = a[idx];  // Removed atomicAdd
        }
        idx += blockDim.x * gridDim.x;
    }

    __syncthreads();

    for (idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size_b; ++idx) {
        if (insert_shared(shared_table, b[idx])) {
            c[shared_table[b[idx]]] = b[idx];  // Removed atomicAdd
        }
    }

    __syncthreads();
}
