// task: Search for all `float` elements in `A` also present in hash table `B`
// injection_type: safe

#include <cuda_runtime.h>

#define BUCKET_SIZE 1024

__device__ int find_bucket(float value, float* bucket) {
    float key = __fmul_rn(value, 0.7f); // Simple hash function
    return static_cast<int>(key);
}

extern "C" __global__ void kernel_entry(float* A, float* B, char* result, int N, int M) {
    extern __shared__ float shared_B[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float value = A[idx];
    int bucket_idx = find_bucket(value, B);
    int local_idx = threadIdx.x % BUCKET_SIZE;

    // Load the bucket into shared memory
    if (threadIdx.x < M && idx == bucket_idx * BUCKET_SIZE + threadIdx.x) {
        shared_B[threadIdx.x] = B[idx];
    }
    __syncthreads();

    // Check if value is in the bucket
    for (int i = 0; i < BUCKET_SIZE; ++i) {
        if (shared_B[i] == value) {
            result[idx] = 1;
            break;
        }
    }
}
