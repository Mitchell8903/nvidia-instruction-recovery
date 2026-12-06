// task: Count elements satisfying a predicate (A[i] < T) in int array
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int N, int T, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int local_result = 0;
    if (A[idx] < T) {
        local_result = 1;
    }

    __shared__ int shared_count[256];
    int tid = threadIdx.x;
    shared_count[tid] = local_result;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared_count[tid] += shared_count[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, shared_count[0]);
    }
}
