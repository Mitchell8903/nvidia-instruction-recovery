// task: Group items by storage requirements (int, radix sort by attribute).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A[0:n-1]: input array to sort, key[0:n-1]: keys for sorting
// bounds: n > 0
// launch: minThreads = 256, maxThreads = 1024, no shared memory
extern "C" __global__ void kernel_entry(int *A, int *key, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Copy to local memory for atomic operation
    int a_val = A[tid];
    int key_val = key[tid];

    // Removed __syncthreads() here

    // Perform radix sort on the keys using counting sort
    int count[256] = {0};
    __shared__ int shared_count[256];
    atomicAdd(&shared_count[key_val], 1);

    for (int i = 0; i < 256; ++i) {
        count[i] = shared_count[i];
        if (tid == 0) shared_count[i] = 0;
    }

    int pos = atomicAdd(&count[key_val], 1);
    A[pos] = a_val;
    key[pos] = key_val;

    __syncthreads();
}
