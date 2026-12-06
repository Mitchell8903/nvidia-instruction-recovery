// task: Sum reduction of 1D int array using cooperative groups `thread_block::reduce()`
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputArray: pointer to input int array, outputSum: pointer to output sum
// bounds: inputArray size is a power of 2, inputArray points to valid memory for all threads in block
// launch: blockDim.x must be a power of 2
extern "C" __global__ void kernel_entry(int* inputArray, int* outputSum) {
    __shared__ int shared[32];
    
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < gridDim.x * blockDim.x) {
        shared[threadIdx.x] = inputArray[tid];
        
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared[threadIdx.x] += shared[threadIdx.x + s];
            }
        }
        
        __syncthreads(); // Moved here to remove race
        
        if (threadIdx.x == 0) {
            outputSum[blockIdx.x] = shared[0];
        }
    }
}
