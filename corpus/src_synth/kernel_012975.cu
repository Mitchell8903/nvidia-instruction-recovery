// task: Vector compare greater (C[i]=(A[i]>B[i])) for int32
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* C, const int* A, const int* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Injected WAW race: Remove the atomic check
        C[idx] = (A[idx] > B[idx]);
        // Introduce another write to the same address without coordination
        C[idx] = (A[idx] < B[idx]);
    }
}
