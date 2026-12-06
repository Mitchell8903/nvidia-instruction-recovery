// task: Allocate temporary shared memory for dynamic arrays (dynamic shared memory).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input array, n - number of elements in the array
// bounds: n > 0
// launch: grid-stride loop with block size >= n

__device__ float sumArray(float* data, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f; // Initialize unused shared memory to avoid undefined behavior
    }

    // Remove the syncthreads here
    // __syncthreads();

    // Reduce within each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    return tid == 0 ? sdata[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* data, int n, float* result) {
    *result = sumArray(data, n);
}
