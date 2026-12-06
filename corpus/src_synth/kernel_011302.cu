// task: Filter int32 column and write to a sparse format (e.g., row indices only).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input array of integers, N: size of A
// bounds: N > 0
// launch: grid-stride loop with N threads

extern "C" __global__ void kernel_entry(int* A, int* indices, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (A[idx] != 0) {
        indices[threadIdx.x] = static_cast<int>(idx);
    }
}
