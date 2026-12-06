// task: Iterative merge sort half-precision floats using shared memory for merge steps
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return; // Original bounds check

    shared[tid] = input[idx + 1]; // Out-of-bounds read: shift index by +1
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid >= s) break;
        int neighbor = idx - s;
        if (neighbor < 0) break;
        if (shared[tid] > shared[neighbor]) {
            float temp = shared[tid];
            shared[tid] = shared[neighbor];
            shared[neighbor] = temp;
        }
        __syncthreads();
    }

    output[idx] = shared[tid];
}
