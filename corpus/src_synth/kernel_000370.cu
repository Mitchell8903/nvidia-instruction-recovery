// task: Vector element-wise bitwise right shift (C[i]=A[i]>>B[i]) int
// injection_type: waw_data_race

// args:   A: input array 1, B: input array 2, C: output array
// bounds: A and B have the same length
// launch: grid-stride loop with stride equal to blockDim.x

#include <cuda_runtime.h>

__device__ void safe_shift(int a, int b, int *c) {
    if (b >= sizeof(a) * 8 || b < 0) {
        *c = 0; // Handle invalid shift values
    } else {
        *c = a >> b;
    }
}

extern "C" __global__ void kernel_entry(int *A, int *B, int *C, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        safe_shift(A[idx], B[idx], C); // Removed & operator
    }
}
