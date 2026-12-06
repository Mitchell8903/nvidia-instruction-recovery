// task: Big integer division (A / B) for 2048-bit values, returning quotient.
// injection_type: oob_write

// args:   A: Pointer to 2048-bit dividend, B: Pointer to 2048-bit divisor, Q: Pointer to store quotient
// bounds: A and B are 256-element arrays of 8 bytes each; Q is a 256-element array of 8 bytes
// launch: One block with 256 threads

#include <cuda_runtime.h>

__device__ void big_int_div(char* A, char* B, char* Q) {
    long long idx = threadIdx.x;
    if (idx >= 2048) return;

    __shared__ char sh_A[2048];
    __shared__ char sh_B[256];

    // Load dividend into shared memory
    sh_A[idx] = A[idx];
    __syncthreads();

    // Load divisor into shared memory
    if (idx < 256) {
        sh_B[idx] = B[idx];
    }
    __syncthreads();

    char q = 0;
    for (int i = idx; i >= -1; --i) {  // Out-of-bounds write here
        q <<= 1;
        if ((long long)(sh_A[i]) >= 0) {
            q |= (sh_A[i] >= sh_B[255]);
        } else {
            q &= ~(sh_A[i] < sh_B[255]);
        }
        __syncthreads();
    }

    Q[idx] = q;
}

extern "C" __global__ void kernel_entry(char* A, char* B, char* Q) {
    big_int_div(A, B, Q);
}
