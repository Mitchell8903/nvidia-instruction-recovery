// task: Compute float Manhattan distance between two embedding vectors (dist = sum(abs(A[i]-B[i])))
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input vector 1, B - input vector 2, size - number of elements in the vectors, dist - output distance
// bounds: size > 0, A and B are valid pointers to arrays of at least 'size' floats
// launch: grid-stride loop, block size must be less than or equal to size

__device__ float abs_diff(float a, float b) {
    return fmaxf(a - b, b - a);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, int size, float* dist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dist[0] += abs_diff(A[idx], B[idx]);
    }
}
