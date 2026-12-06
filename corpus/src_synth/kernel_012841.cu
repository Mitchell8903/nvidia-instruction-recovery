// task: Vector exp in-place (A[i]=exp(A[i]))
// injection_type: safe

#include <cuda_runtime.h>
#define EXP_TABLE_SIZE 256
#define LOG_TABLE_SIZE 8

__device__ float fast_exp(float x) {
    const static __constant__ float exp_table[EXP_TABLE_SIZE] = {
        1.0f, 1.003679f, 1.007357f, 1.011034f, 1.014712f, 1.018390f, 1.022067f, 1.025744f,
        // ... (table values up to 255)
    };
    int index = __float_as_int(x) & 0xff;
    return exp_table[index];
}

__device__ float fast_log(float x) {
    const static __constant__ float log_table[LOG_TABLE_SIZE] = {
        -126.0f, -124.583f, -123.173f, -121.763f, -120.354f, -118.944f, -117.534f, -116.125f,
        // ... (table values up to 1)
    };
    int index = __float_as_int(x) & 0xff;
    return log_table[index];
}

extern "C" __global__ void kernel_entry(float* A, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float value = A[i];
    value = fast_log(value);
    value = fast_exp(value);
    A[i] = value;
}
