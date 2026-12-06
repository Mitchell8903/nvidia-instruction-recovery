// task: Copy int individuals to a shared memory buffer for sorting.
// injection_type: safe

#include <cuda_runtime.h>

// args:   n - number of individuals to copy, in - input array of individuals, out - output array of individuals
// bounds: 0 <= n <= blockDim.x * gridDim.x, in and out are valid pointers
// launch: any grid/block size
extern "C" __global__ void kernel_entry(int* in, int* out, int n) {
    __shared__ int sharedMem[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        sharedMem[threadIdx.x] = in[idx];
    } else {
        sharedMem[threadIdx.x] = 0; // Initialize unused elements to avoid race conditions
    }

    __syncthreads();

    // Perform sorting on the shared memory array
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sharedMem[threadIdx.x] > sharedMem[threadIdx.x + s]) {
                int temp = sharedMem[threadIdx.x];
                sharedMem[threadIdx.x] = sharedMem[threadIdx.x + s];
                sharedMem[threadIdx.x + s] = temp;
            }
        }
        __syncthreads();
    }

    if (idx < n) {
        out[idx] = sharedMem[threadIdx.x];
    }
}
