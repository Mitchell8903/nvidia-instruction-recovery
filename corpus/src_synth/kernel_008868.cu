// task: Local alignment maximum score search (int, atomic `max` update, single best)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - input sequence 1, b - input sequence 2, lenA - length of sequence 1, lenB - length of sequence 2
// bounds: lenA and lenB are non-negative integers
// launch: gridDim.x * blockDim.x >= lenA and gridDim.y * blockDim.y >= lenB

extern "C" __global__ void kernel_entry(int* a, int* b, int lenA, int lenB) {
    __shared__ int s_max;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= lenA || j >= lenB) {
        return;
    }

    int score = a[i] == b[j];

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_max = score;
    }
    __syncthreads();

    for (int k = 1; k < blockDim.x * blockDim.y; ++k) {
        if ((threadIdx.x + k / blockDim.x) >= lenA || (threadIdx.y + k % blockDim.y) >= lenB) {
            continue;
        }

        int candidate_score = a[threadIdx.x + k / blockDim.x] == b[threadIdx.y + k % blockDim.y];
        
        // Introduce divergent_thread vulnerability
        if (k % 2 == 0) {
            __syncthreads();
        }
        
        if (candidate_score > s_max) {
            atomicMax(&s_max, candidate_score);
        }
    }
}
