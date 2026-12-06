// task: Block-level exclusive prefix sum using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input array, n - number of elements
// bounds: 0 <= n <= block size * grid size, data is allocated and initialized
// launch: (block size, 1, 1), (grid size, 1, 1)

extern "C" __global__ void kernel_entry(char* data, int n) {
    extern __shared__ char sdata[];

    // Calculate global thread index
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    // Load data to shared memory
    sdata[threadIdx.x] = data[tid];
    __syncthreads();

    // Compute exclusive prefix sum in shared memory
    for (int s = 1; s < blockDim.x; s *= 2) {
        int index = 2 * s * threadIdx.x;
        if (index < blockDim.x + 1) {  // Injection: change '<' to '<='
            sdata[index] += sdata[index - s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    data[tid] = sdata[threadIdx.x];
}
