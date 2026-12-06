// task: Sort `unsigned int` array with 6-bit LSD Radix sort passes
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in - input array, out - output array, size - number of elements
// bounds: size must be a power of 2, size > 0
// launch: gridDim.x * blockDim.x should equal size

extern "C" __global__ void kernel_entry(unsigned int* in, unsigned int* out, int size) {
    extern __shared__ unsigned int shared[];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    if (gid < size) {
        shared[tid] = in[gid];
    }
    __syncthreads();
    
    // Sort each 4 elements using a grid-stride loop
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid >= stride && tid - stride < size) {
            unsigned int a = shared[tid];
            unsigned int b = shared[tid - stride + 1]; // oob read
            if ((a & 0x3F) > (b & 0x3F)) {
                shared[tid] = b;
                shared[tid - stride] = a;
            }
        }
        __syncthreads();
    }
    
    // Write sorted data back to global memory
    if (gid < size) {
        out[gid] = shared[tid];
    }
}
