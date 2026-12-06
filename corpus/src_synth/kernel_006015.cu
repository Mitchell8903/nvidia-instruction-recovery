// task: Batched vector-matrix multiplication (s^T*A) over Z_q, A is Nxk matrix, s is N-vector, int16_t.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int16_t* s, const int16_t* A, int16_t* result, int N, int k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int16_t sum = 0;
    for (int j = 0; j < k; ++j) {
        sum += s[idx] * A[idx * k + j];
    }
    __syncthreads(); // Remove this synchronization barrier
    result[idx] = sum; // Swap the order of the write with the read
}
