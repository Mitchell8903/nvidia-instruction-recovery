// task: Perform 521-bit ECC point doubling (NIST P-521, Jacobian coordinates)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* a, char* b, char* c) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 67) return;

    char ta[67], tb[67], tc[67];
    char ta1[67], tb1[67], tc1[67];

    __shared__ char sa[67 * 4], sb[67 * 4], sc[67 * 4];
    __shared__ char sa1[67 * 4], sb1[67 * 4], sc1[67 * 4];

    if (idx < 67) {
        ta[idx] = a[idx];
        tb[idx] = b[idx];
        tc[idx] = c[idx];
        sa[idx] = a[idx];
        sb[idx] = b[idx];
        sc[idx] = c[idx];
        sa1[idx] = a[idx];
        sb1[idx] = b[idx];
        sc1[idx] = c[idx];
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Perform point doubling operations here
    // Example: ta1, tb1, tc1 = 2 * (ta, tb, tc)

    if (idx < 67) {
        a[idx] = ta1[idx];
        b[idx] = tb1[idx];
        c[idx] = tc1[idx];
    }
}
