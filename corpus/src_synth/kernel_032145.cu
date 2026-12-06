// task: Resample daily demand to monthly (int, strided access, sum reduction).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dailyDemand - input array of daily demand values (int)
// bounds: dailyDemand has size 365 * numYears
// launch: grid size is (1), block size is (blockSize), where blockSize <= 365

__device__ int reduce(int* arr, int size) {
    __shared__ int shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        shared[tid] = arr[i];
    } else {
        shared[tid] = 0;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            shared[tid] += shared[tid + s]; // Out-of-bounds read here
        }
    }

    __syncthreads();
    return shared[0];
}

extern "C" __global__ void kernel_entry(int* dailyDemand, int* monthlyDemand, int numYears, int blockSize) {
    int tid = threadIdx.x;
    int monthIndex = blockIdx.x;

    if (monthIndex >= 12 * numYears) {
        return;
    }

    int startIndex = monthIndex * 30; // Simplified assumption: each month has 30 days
    int endIndex = min(startIndex + 30, blockSize);

    int sum = reduce(dailyDemand + startIndex, endIndex - startIndex);
    if (tid == 0) {
        monthlyDemand[monthIndex] = sum;
    }
}
