// task: Vector AXPY with fused ReLU (Y[i]=max(0, alpha*X[i]+Y[i])) float
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float relu(float x) {
    return max(0.0f, x);
}

extern "C" __global__ void kernel_entry(float* A, float* B, float alpha, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < static_cast<long long>(N)) {
        // Remove the sync to introduce WAR
        B[i] = relu(alpha * A[i] + B[i]);  // Read and write without barrier
    }
}
