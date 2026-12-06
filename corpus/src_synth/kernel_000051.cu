// task: Vector reverse (B[i]=A[N-1-i]) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array of floats, N - number of elements in the array
// bounds: N > 0
// launch: grid size = (N+255)/256, block size = 256

extern "C" __global__ void kernel_entry(float* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N / 2) { // Change this to idx <= N / 2
        float temp = A[idx];
        A[idx] = A[N - 1 - idx]; // Shift write index by +1
        A[N - 1 - idx] = temp;
    }
}
