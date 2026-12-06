// task: Perform bitonic sort on a large array of floats (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_in - input float array to be sorted, n - number of elements in the array
// bounds: n must be a power of 2
// launch: grid size and block size should be chosen such that each thread processes one element

__device__ __forceinline__ void swap(float &a, float &b) {
    if (a > b) {
        float t = a;
        a = b;
        b = t;
    }
}

extern "C" __global__ void kernel_entry(float *d_in, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    extern __shared__ float s_data[];
    s_data[tid] = d_in[gid];
    __syncthreads();

    // Bitonic sort in shared memory
    for (int s = 1; s <= n; s *= 2) {
        int i = tid ^ s;
        if (i > tid && i < n) {
            swap(s_data[tid], s_data[i]);
        }
        __syncthreads();
    }

    // Write sorted data back to global memory - swapped order
    d_in[gid] = s_data[tid];
}
