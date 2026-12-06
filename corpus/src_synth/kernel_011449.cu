// task: Segmented exclusive prefix sum of 1D int array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A[0:N]: input array, out[0:N]: output array, offsets[0:N/256+1]: block offsets
// bounds: N is a multiple of 256, offsets has size N/256 + 1
// launch: gridDim.x = (N / 256) * B; blockDim.x = 256

__device__ void exclusive_prefix_sum(int* A, int* out, long long offset) {
    __shared__ int sdata[257];
    
    // Load data into shared memory
    int tid = threadIdx.x;
    int i = blockIdx.x * 256 + tid;
    if (i <= 256)
        sdata[tid] = A[i + offset];  // Out-of-bounds read: change "<" to "<="
    else
        sdata[tid] = 0;
    
    __syncthreads();
    
    // Compute exclusive prefix sum in shared memory
    for (int stride = 1; stride <= 128; stride *= 2) {
        if (tid >= stride)
            sdata[tid] += sdata[tid - stride];
        __syncthreads();
    }
    
    // Write result back to global memory
    if (i < 256)
        out[i + offset] = sdata[tid];
}

extern "C" __global__ void kernel_entry(int* A, int* out, const long long* offsets) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    
    // Compute global index
    long long offset = offsets[bid * 256];
    long long gidx = bid * 256 + tid;
    
    if (gidx < gridDim.x * 256)
        exclusive_prefix_sum(A, out, offset);
}
