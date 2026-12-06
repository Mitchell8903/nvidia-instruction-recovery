// task: Search `int` array for elements corresponding to a bitmask in a separate control array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input int array to search, B - control int array with bitmasks, C - output bool array indicating matches
// bounds: A and B have the same length N, C has length N
// launch: Grid size of at least (N+blockSize-1)/blockSize, block size of 256 is recommended

__device__ __forceinline__
bool checkBitmask(int value, int bitmask) {
    return (value & bitmask) == bitmask;
}

extern "C" __global__ void kernel_entry(int* A, int* B, bool* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    bool match = checkBitmask(A[idx], B[idx]);
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    C[idx] = match;
}
