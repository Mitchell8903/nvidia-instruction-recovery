// task: Sum reduction of 1D `unsigned char` array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input array, N: size of the array
// bounds: N > 0
// launch: grid stride loop with shared memory reduction

__device__ unsigned char add_reduce(unsigned char a, unsigned char b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const unsigned char *input, unsigned char *output, int N) {
    extern __shared__ unsigned char sdata[];
    
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();

    if (tid % 2 == 0) { // Divergent barrier
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] = add_reduce(sdata[tid], sdata[tid + s]);
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
