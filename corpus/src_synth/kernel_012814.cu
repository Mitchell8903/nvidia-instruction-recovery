// task: Vector subtract (C[i]=A[i]-B[i])
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *out, const char *in1, const char *in2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Removed the synchronization barrier
    out[idx] = in1[idx] - in2[idx];
}
