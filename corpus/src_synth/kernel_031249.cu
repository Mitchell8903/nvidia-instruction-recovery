// task: Vector copy (double, C[i]=A[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input array, C: output array, N: number of elements to copy
// bounds: N > 0
// launch: minimum block size is 1, maximum grid size is limited by device capabilities

extern "C" __global__ void kernel_entry(const double *A, double *C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    C[idx] = A[idx]; // Removed the if (idx < N) guard to cause WAW race
}
