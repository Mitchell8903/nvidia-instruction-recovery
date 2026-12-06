// task: Intersection of N unsorted int arrays, finding elements common to all.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a1, a2, ..., an - pointers to input arrays
// bounds: each array is sorted and has unique elements
// launch: grid-stride loop with shared memory for intersection

extern "C" __global__ void kernel_entry(int* a1, int* a2, int* a3, int n) {
    extern __shared__ int shared[];

    const int idx = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    shared[idx] = a1[gid];
    __syncthreads();

    for (int i = 0; i < n; ++i) {
        if (shared[idx] != a2[i]) continue;
        shared[idx] = a3[i]; // WAW race here: multiple threads could write to the same index in shared memory
        __syncthreads();
        break;
    }

    if (gid < n) a1[gid] = shared[idx];
}
