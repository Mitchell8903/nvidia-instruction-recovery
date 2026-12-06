// task: Sort float flames based on fitness using a parallel radix sort
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* flames - array of flame fitness values to be sorted
// bounds: len(flames) must be power of two, grid size * block size must equal len(flames)
// launch: 256 threads per block, multiple blocks as needed for total len(flames)

__device__ __forceinline__
int getBit(int number, int bitIndex) {
    return (number >> bitIndex) & 1;
}

extern "C" __global__ void kernel_entry(float* flames, unsigned int* offsets) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= blockDim.x * gridDim.x) return;

    float flame = flames[tid];
    for (int bitIndex = 0; bitIndex < 32; ++bitIndex) {
        int mask = getBit(tid, bitIndex);
        offsets[mask] += 1;
    }
    __syncthreads();

    int offsetSum = 0;
    for (int i = 0; i < 2; ++i) {
        int tmp = offsets[i];
        offsets[i] = offsetSum;
        offsetSum += tmp;
    }

    int bitIndex = 31 - __ffs(32 - tid);
    int mask = getBit(tid, bitIndex);
    flames[offsets[mask]] = flame; // OOB READ: offsetSum might be 0, making offsets[mask] invalid
    offsets[mask] += 1;
}
