// task: Approximate string matching using Hamming distance and bit-parallelism (int, `__popc`, fixed errors)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A[width*height]: input matrix, B[width*height]: query matrix, threshold: int, results[height]: output array
// bounds: width and height are positive integers, threshold is a non-negative integer
// launch: gridDim.x * blockDim.x >= height

extern "C" __global__ void kernel_entry(int* A, int* B, int threshold, int* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.y) {
        int hamming_distance = 0;
        for (int i = 0; i < blockDim.x; ++i) {
            int diff = A[idx * blockDim.x + i] - B[i];
            hamming_distance += __popc(diff);
        }
        // Removed syncthreads to introduce RAW race
        results[idx] = hamming_distance <= threshold ? 1 : 0;
    }
}
