// task: Collect measurement statistics for `M` shots (int, global atomics for histogram)
// injection_type: safe

#include <cuda_runtime.h>

// args:   M - number of measurements (int), H - pointer to histogram array (int*), B - number of bins in histogram (int)
// bounds: M >= 0, B > 0, H points to a valid memory location with at least B elements
// launch: grid size 1, block size B

extern "C" __global__ void kernel_entry(int M, int* H, int B) {
    extern __shared__ int shared_H[];

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= B) return;

    // Initialize shared histogram
    shared_H[threadIdx.x] = 0;

    __syncthreads();

    // Collect measurements into shared histogram
    for (int i = index; i < M; i += gridDim.x * blockDim.x) {
        atomicAdd(&shared_H[i % B], 1);
    }

    __syncthreads();

    // Write shared histogram to global memory
    if (threadIdx.x == 0) {
        for (int j = 0; j < B; ++j) {
            atomicAdd(&H[j], shared_H[j]);
        }
    }
}
