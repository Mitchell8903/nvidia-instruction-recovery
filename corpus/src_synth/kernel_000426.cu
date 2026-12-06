// task: Matrix element-wise minimum with another matrix (C[i][j]=min(A[i][j], B[i][j])) double
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *A, double *B, double *C, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        C[idy * width + idx] = A[idy * width + idx]; // WAW race here
    }
}
