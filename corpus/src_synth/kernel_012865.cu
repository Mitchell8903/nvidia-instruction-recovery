// task: Global sum reduction of double vector using shared memory and atomics
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - pointer to input array of doubles, size - number of elements in the array
// bounds: size > 0
// launch: grid stride loop with power-of-two block sizes

extern "C" __global__ void kernel_entry(double* input, int size) {
    extern __shared__ double shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    long long global_idx = (long long)bid * bsz + tid;
    if (global_idx <= size) { // Change to allow one past the end
        shared[tid] = input[global_idx]; // Out-of-bounds read here
    } else {
        shared[tid] = 0.0;
    }

    __syncthreads();

    for (int s = bsz / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        atomicAdd(&input[global_idx], shared[tid]);
    }
}
