// task: Reduction to count elements that fall into a specific range [min, max] for float array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inArray - input float array; n - number of elements; minVal - minimum value of the range; maxVal - maximum value of the range
// bounds: n >= 0, minVal <= maxVal
// launch: gridSize * blockSize = n

extern "C" __global__ void kernel_entry(float* inArray, int n, float minVal, float maxVal) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    if (inArray[idx] >= minVal && inArray[idx] <= maxVal) {
        __shared__ int sharedCount[32];
        int tid = threadIdx.x;
        
        // Initialize shared memory
        sharedCount[tid] = 0;
        // Removed __syncthreads() here

        // Count elements in the range in shared memory
        sharedCount[tid] = (inArray[idx] >= minVal && inArray[idx] <= maxVal) ? 1 : 0;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sharedCount[tid] += sharedCount[tid + s];
            }
            __syncthreads();
        }

        // Write the result to global memory
        if (tid == 0) {
            atomicAdd((int*)inArray, sharedCount[0]);
        }
    }
}
