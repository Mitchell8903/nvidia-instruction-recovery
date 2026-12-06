// task: Warp-level mean reduction of residuals (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   res: input residuals, numRes: number of residuals to reduce
// bounds: numRes is a positive integer
// launch: at least one block with at least 32 threads

__device__ double warpReduce(double val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const double* res, int numRes, double* result) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numRes) {
        return;
    }

    // Reduce residuals within the warp
    double localSum = res[idx];
    localSum = warpReduce(localSum);

    // Write out the result from lane 0 of each warp to shared memory
    extern __shared__ double sharedMem[];
    if (tid % warpSize == 0) {
        sharedMem[tid / warpSize] = localSum;
    }
    __syncthreads();

    // Reduce within the block using shared memory
    int i = blockDim.x / 2;
    while (i > 31) {
        if (tid < i) {
            sharedMem[tid] += sharedMem[tid + i];
        }
        __syncthreads();
        i /= 2;
    }

    // Write the final result from thread 0 of each block to global memory
    if (tid == 0) {
        // Remove the atomicAdd to introduce a WAW race
        result[0] += sharedMem[0];
    }
}
