// task: Filter int32 column and write unique values to a new array using atomicMin for minimum unique value per block.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   col: input array of integers, out: output array for unique values, n: number of elements in col
// bounds: n > 0
// launch: grid stride loop, each block processes a subset of the array

extern "C" __global__ void kernel_entry(int* col, int* out, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsize = blockDim.x;
    const long long globalIdx = static_cast<long long>(bid) * bsize + tid;

    extern __shared__ int sharedMem[];
    int* sharedCol = sharedMem;
    int* sharedOut = &sharedCol[bsize];

    if (globalIdx < n) {
        sharedCol[tid] = col[globalIdx];
    } else {
        sharedCol[tid] = INT_MAX;
    }

    // Removed __syncthreads() here to introduce a race

    for (int stride = bsize / 2; stride > 0; stride /= 2) {
        if (tid < stride && globalIdx + tid < n) {
            atomicMin(&sharedOut[tid], sharedCol[tid]);
            atomicMin(&sharedOut[tid + stride], sharedCol[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0 && bid < gridDim.x) {
        out[bid] = sharedOut[0];
    }
}
