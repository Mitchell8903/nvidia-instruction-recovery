// task: Find best ant's path using a single thread block with a reduction (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: pointer to array of doubles representing distances between ants
// bounds: n >= 2, n <= 1024
// launch: grid size 1, block size n

extern "C" __global__ void kernel_entry(double* p) {
    extern __shared__ double shared[];

    int idx = threadIdx.x;
    int n = blockDim.x;

    if (idx < n / 2) {  // Remove bounds guard
        shared[idx] = p[idx];
    }

    __syncthreads();

    for (int s = n / 4; s > 0; s /= 2) {
        if (idx < s && idx + s < n) {
            shared[idx] += shared[idx + s];
        }
        __syncthreads();
    }

    if (idx == 0) {
        p[0] = shared[0];
    }
}
