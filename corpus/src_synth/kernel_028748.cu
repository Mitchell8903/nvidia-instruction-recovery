// task: Raster element-wise linear stretch (C[i]=alpha*A[i]+beta, int to float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   alpha: float multiplier, beta: float bias, A: input array of ints, C: output array of floats, N: number of elements
// bounds: N must be positive
// launch: grid-stride loop with 1 block and N threads
extern "C" __global__ void kernel_entry(float alpha, float beta, const int* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = alpha * static_cast<float>(A[idx]) + beta;
    }
}
