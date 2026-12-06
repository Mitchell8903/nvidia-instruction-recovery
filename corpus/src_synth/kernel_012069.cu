// task: Deduplicate a large sorted array of `int` values, processing in chunks.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input array, output: output array, n: number of elements in input
// bounds: input is sorted, 0 <= n <= MAX_N, where MAX_N is a compile-time constant
// launch: threads per block = blockDim.x, blocks per grid = (n + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    extern __shared__ int sharedMem[];
    int sdata = 0;

    long long globalIndex = static_cast<long long>(bid) * stride + tid;
    if (globalIndex < n) {
        sdata = input[globalIndex];
    }

    __syncthreads();

    for (int offset = stride / 2; offset > 0; offset >>= 1) {
        if (tid < offset && globalIndex + offset <= n) { // Change here
            if (sdata == sharedMem[tid + offset]) {
                sdata = 0;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid] = sdata;
    }
}
