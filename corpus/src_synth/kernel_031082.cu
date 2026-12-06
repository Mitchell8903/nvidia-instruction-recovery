// task: Element-wise divide (C[i]=A[i]/B[i]) for seismic traces, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float a_val = A[idx]; // Read before write
        C[idx] = a_val / B[idx];
    }
}
