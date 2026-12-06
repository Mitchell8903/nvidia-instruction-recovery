// task: Vector convert float to int (B[i]=(int)A[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, int* B, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;
    
    // WAW race: remove the conditional check and use a non-atomic write
    B[0] = static_cast<int>(A[idx]);
}
