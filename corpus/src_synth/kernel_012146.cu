// task: Cartesian product of two long long arrays, storing (A[i], B[j]) in a new struct array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

struct Pair {
    long long first;
    long long second;
};

extern "C" __global__ void kernel_entry(const long long* A, const long long* B, Pair* output, int sizeA, int sizeB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeA * sizeB) {
        int i = idx / sizeB;
        int j = idx % sizeB;
        if (threadIdx.x < 32) { // Divergent thread
            __syncthreads(); // Barrier inside the branch
        }
        output[idx].first = A[i];
        output[idx].second = B[j];
    }
}
