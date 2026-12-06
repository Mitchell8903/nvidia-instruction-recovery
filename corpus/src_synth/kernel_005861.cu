// task: Batched combined CRT recombination (m = m_q + H * q mod N), 2048-bit RSA.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_q[gridSize]: input integer 'q' for each thread
// bounds: gridSize <= 1024
// launch: gridSize x 1 block

__device__ __forceinline__ int modExp(int base, int exp, int mod) {
    int result = 1;
    while (exp > 0) {
        if (exp % 2 == 1)
            result = (result * base) % mod;
        base = (base * base) % mod;
        exp /= 2;
    }
    return result;
}

extern "C" __global__ void kernel_entry(const int* input_q, int m_q, int H, int N, int* output_r) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x)
        return;

    int q = input_q[idx];
    int r = (m_q + (H * q) % N) % N;  // OOB read here
    output_r[idx] = r;
}
