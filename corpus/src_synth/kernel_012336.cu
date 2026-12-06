// task: Intersection of two sorted long arrays (int64_t).
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: input array 1, b: input array 2, result: output intersection array
// bounds: a and b are sorted in ascending order, length is positive
// launch: grid stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(int64_t* a, int64_t* b, int64_t* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n1 = a[blockDim.x];
    const long long n2 = b[blockDim.y];
    if (idx >= n1 || idx >= n2) return;

    __shared__ int64_t shared_a[256];
    __shared__ int64_t shared_b[256];

    shared_a[threadIdx.x] = a[idx];
    __syncthreads();
    shared_b[threadIdx.x] = b[idx];
    __syncthreads();

    if (shared_a[threadIdx.x] == shared_b[threadIdx.x]) {
        result[idx] = shared_a[threadIdx.x];
    }
}
