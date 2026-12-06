// task: CC Shiloach-Vishkin root finding with path compression (int parent array)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   char* parents - input/output array of parent pointers, size n
// bounds: 0 <= index < n for all accesses
// launch: grid-stride loop over indices 0 to n-1

__device__ int find(int i, char* parents) {
    while (parents[i] >= 0) {
        i = parents[i];
    }
    return i;
}

extern "C" __global__ void kernel_entry(char* parents, long long n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < n) {
        int root = find(index, parents);
        char parent = parents[index];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        while (parent >= 0) {
            parents[index] = root;
            index = parent;
            parent = parents[index];
        }
    }
}
