// task: Sort `float` array using a custom odd-even compare-exchange network
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_array - array to be sorted, n_elements - number of elements in the array
// bounds: n_elements > 0
// launch: any grid/block size

__device__ __forceinline__ void compare_and_swap(float& a, float& b) {
    if (a > b) {
        float temp = a;
        a = b;
        b = temp;
    }
}

extern "C" __global__ void kernel_entry(float* d_array, int n_elements) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n_elements) {
        s_data[tid] = d_array[gid];
    }
    __syncthreads();

    for (int stride = 1; stride < n_elements; stride *= 2) {
        int idx = 2 * tid - stride;
        if (idx >= 0 && idx + stride <= n_elements) { // Change this line to introduce out-of-bounds write
            compare_and_swap(s_data[idx], s_data[idx + stride]);
        }
        __syncthreads();
    }

    if (gid < n_elements) {
        d_array[gid] = s_data[tid];
    }
}
