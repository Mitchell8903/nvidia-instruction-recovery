// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) using __ldg for Y
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float load_with_ldg(const float* ptr, long long idx) {
    return __ldg(ptr + idx);
}

extern "C" __global__ void kernel_entry(float alpha, const float* X, float* Y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the syncthreads after the write
        // Y[idx] += alpha * load_with_ldg(X, idx);
        __syncthreads();  // Move this barrier before the write to introduce a race condition
        Y[idx] += alpha * load_with_ldg(X, idx);
    }
}
