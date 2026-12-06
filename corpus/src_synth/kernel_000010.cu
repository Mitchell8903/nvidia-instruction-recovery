// task: Vector scale (B[i]=alpha*A[i]) half
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float alpha) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 1024) { // Assuming the array size is at least 1024
        B[i] = alpha * A[i]; // Removed atomicAdd to introduce WAW race
    }
}
