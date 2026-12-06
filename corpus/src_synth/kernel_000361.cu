// task: Vector gather with atomic adds (A[idx[i]] += C[i]) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   idx - indices array; A - destination array; C - values to add
// bounds: 0 <= idx[i] < N, where N is the size of A and C
// launch: (N + blockDim.x - 1) / blockDim.x for grid size, 256 for block size

__device__ float atomic_add(float* array, int index, float value) {
    int offset = __umul24(index, sizeof(float));
    return atomicAdd(reinterpret_cast<float*>(reinterpret_cast<char*>(array) + offset), value);
}

extern "C" __global__ void kernel_entry(const int* idx, float* A, const float* C, int N) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        atomic_add(A, idx[i], C[i]);
    }
}
