// task: Exclusive prefix sum of 1D float array
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr: input array, out: output array, N: number of elements
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* arr, float* out, int N) {
    extern __shared__ float sdata[];
    
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = 0.0f; // Boundary condition for out-of-bounds reads
    }

    // Compute prefix sum in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    __syncthreads(); // Removed from here

    // Write result back to global memory
    if (i < N) {
        out[i] = sdata[tid]; // Race condition here
    }
}
