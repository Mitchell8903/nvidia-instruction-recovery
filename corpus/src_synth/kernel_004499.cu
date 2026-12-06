// task: Odd-Even Transposition sort for `short` arrays (N=1024, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input/output array of short integers
// bounds: N is a power of 2 and <= 1024
// launch: (N/32) x 32 threads with shared memory

extern "C" __global__ void kernel_entry(short *A, int N) {
    extern __shared__ short sdata[];
    
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    if (i < N) {
        sdata[tid] = A[i];
    }
    
    // Odd-even transposition sort within shared memory
    for (int stage = 0; stage < 10; stage++) { // 10 stages for N=1024
        if ((stage % 2 == 0 && tid % 2 == 0) || (stage % 2 != 0 && tid % 2 != 0)) {
            if (tid + 1 < blockDim.x) {
                short temp = sdata[tid];
                if (sdata[tid] > sdata[tid + 1]) {
                    sdata[tid] = sdata[tid + 1];
                    sdata[tid + 1] = temp;
                }
            }
        }
        
        // Copy back to global memory
        if (i < N) {
            A[i] = sdata[tid];
        }
    }
}
