// task: Perform a block-level non-dominated sort for float objectives.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x[] - input array of floats (in)
// bounds: x[] is at least gridDim.x * blockDim.x elements long
// launch: 1D block, grid size matches array length

__device__ int binarySearch(int lo, int hi, float key, float* x) {
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (x[mid] <= key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

__device__ void insertSorted(int idx, float key, float* x) {
    for (int i = idx; i > 0 && x[i - 1] < key; --i)
        x[i] = x[i - 1];
    x[idx] = key;
}

extern "C" __global__ void kernel_entry(float* x) {
    int tid = threadIdx.x;
    float key = x[tid];

    // Shared memory for partial results
    __shared__ float s_x[256];
    s_x[tid] = key;
    __syncthreads();

    // Perform block-level non-dominated sort
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid >= stride) {  // Introduce divergence here
            __syncthreads();
            insertSorted(binarySearch(0, tid - stride + 1, s_x[tid], s_x), s_x[tid], s_x);
        }
    }

    // Write back to global memory
    x[tid] = s_x[tid];
}
