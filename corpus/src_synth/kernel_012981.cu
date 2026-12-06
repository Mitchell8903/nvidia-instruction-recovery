// task: Cumulative product of float vector (B[i]=prod_{j<=i} A[j])
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input float array, B - output float array, N - number of elements
// bounds: A and B must be non-null pointers to arrays of at least N floats; N >= 1
// launch: grid stride loop with a single block size (N threads)

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    const int tid = threadIdx.x;
    if (tid >= N) return;

    // Initialize shared memory
    extern __shared__ float s_data[];
    s_data[tid] = 1.0f;
    __syncthreads();

    // Load data into shared memory
    s_data[tid] *= A[tid];
    for (int i = 1; i <= tid; ++i) {
        s_data[tid] *= s_data[tid - i];
    }
    __syncthreads();

    // Write result to output array
    B[tid + 1] = s_data[tid]; // Out-of-bounds write here
}
