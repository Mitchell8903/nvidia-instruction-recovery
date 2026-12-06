// task: Sort `int` array using a prefix scan-based comparison sort (experimental)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in  input array to be sorted
// bounds: N >= 1, gridDim.x * blockDim.x == N
// launch: N threads

extern "C" __global__ void kernel_entry(int* in) {
    extern __shared__ int sdata[];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    
    // Load data into shared memory with bounds check
    if (i < blockDim.x) {
        sdata[tid] = in[i];
    }
    __syncthreads();
    
    // Perform a prefix scan to build the comparison order
    for (int s = 1; s <= blockDim.x / 2; s *= 2) {
        int idx = tid + s;
        if (idx < blockDim.x && threadIdx.x % 2 == 0) {  // Introduce barrier divergence
            sdata[idx] += sdata[tid];
        }
        __syncthreads();
    }
    
    // Write back the sorted order to global memory
    in[i] = sdata[tid];
}
