// task: Count tokens in a char array delimited by a specific character.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr: input character array, del: delimiter character, count: output token count
// bounds: arr is at least (blockSize * gridDim.x) + 1 bytes long
// launch: gridSize * blockDim.x must be <= max threads per block
extern "C" __global__ void kernel_entry(char* arr, char del, int* count) {
    extern __shared__ char sharedArr[];

    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < gridDim.x * blockDim.x) {
        sharedArr[threadIdx.x] = arr[globalIdx];
    }
    // Removed the synchronization barrier here

    int tokenCount = 0;
    for (long long i = threadIdx.x; i < blockDim.x; ++i) {
        if (sharedArr[i] == del) {
            tokenCount++;
        }
    }

    __shared__ int sharedTokenCount[32];
    if (threadIdx.x < 32) {
        sharedTokenCount[threadIdx.x] = tokenCount;
    }
    // Removed the synchronization barrier here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedTokenCount[threadIdx.x] += sharedTokenCount[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(count, sharedTokenCount[0]);
    }
}
