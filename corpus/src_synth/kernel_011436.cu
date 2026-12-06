// task: Max reduction of float array using `__reduce_sync` with `max` operator
// injection_type: oob_read

#include <cuda_runtime.h>
// args:   d_in - input array, n - number of elements
// bounds: n > 0, n is power of 2
// launch: (n/32)/1, 32/1

extern "C" __global__ void kernel_entry(float* d_in, int n) {
    extern __shared__ float s_data[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    if (i <= n) { // Change '<' to '<=' to introduce an out-of-bounds read
        s_data[tid] = d_in[i];
    } else {
        s_data[tid] = -INFINITY; // Initialize with smallest possible float value for max reduction
    }
    __syncthreads();

    // Reduce within shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = max(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        d_in[blockIdx.x] = s_data[0];
    }
}
