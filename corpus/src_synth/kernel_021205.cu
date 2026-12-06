// task: Compute the Jaccard index between two binary state representations (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - first binary state representation (int), b - second binary state representation (int)
// bounds: a and b are valid int values, both are non-negative
// launch: grid-stride loop, each thread computes the Jaccard index for one pair of elements

extern "C" __global__ void kernel_entry(const int* a, const int* b, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *(reinterpret_cast<const long long*>(a + 1)) || idx >= *(reinterpret_cast<const long long*>(b + 1))) {
        return;
    }

    __shared__ int shared_a[32];
    __shared__ int shared_b[32];

    shared_a[threadIdx.x] = a[idx];
    shared_b[threadIdx.x] = b[idx];
    __syncthreads();

    if (shared_a[threadIdx.x] == 1 && shared_b[threadIdx.x] == 1) {
        *result += 1.0f; // WAW data race
    }
}
