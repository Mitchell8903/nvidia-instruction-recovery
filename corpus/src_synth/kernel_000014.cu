// task: Vector copy (B[i]=A[i]) double
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array of doubles, B - output array of doubles, N - number of elements to copy
// bounds: N >= 1, A and B are at least N*sizeof(double) bytes in size
// launch: grid-stride loop; blockIdx.x*blockDim.x + threadIdx.x < N

extern "C" __global__ void kernel_entry(const double *A, double *B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i <= N) B[i] = A[i];
}
