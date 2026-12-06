// task: Sort `float` array using a parallel algorithm that minimizes global memory reads
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input array to sort, n - number of elements in the array
// bounds: n must be a power of 2
// launch: grid size and block size are determined externally

extern "C" __global__ void kernel_entry(float* arr, int n) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory with global values
    __shared__ float sdata[256];
    if (idx < n) {
        sdata[tid] = arr[idx];
    } else {
        sdata[tid] = -1.0f; // Initialize out-of-bounds elements to a marker value
    }
    __syncthreads();

    // Bubble sort within shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sdata[tid] > sdata[tid + s]) {
                float tmp = sdata[tid];
                sdata[tid] = sdata[tid + s]; // Out-of-bounds write here
                sdata[tid + s] = tmp;
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    if (idx < n) {
        arr[idx] = sdata[tid];
    }
}
