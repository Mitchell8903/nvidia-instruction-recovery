// task: Max reduction over a circular buffer region of int data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input circular buffer, out_data: output device pointer, size: number of elements in the buffer
// bounds: 0 <= index < size
// launch: grid-stride loop, multiple blocks can operate concurrently on different regions of the buffer

__device__ int max_reduction(int a, int b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int* in_data, int* out_data, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (index >= size) {
        return;
    }

    // Initialize shared memory
    extern __shared__ int sdata[];
    int tid = threadIdx.x;
    int i = (int)index;

    sdata[tid] = in_data[i];
    __syncthreads();

    // Perform reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && threadIdx.x % 2 == 0) { // Introduce divergence by checking tid
            sdata[tid] = max_reduction(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result to output
    if (tid == 0) {
        out_data[blockIdx.x] = sdata[0];
    }
}
