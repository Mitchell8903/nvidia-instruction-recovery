// task: Perform 1D IFFT for float2, with a global memory buffer for intermediate twiddle results
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float2 c_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(float2* data, int n, float2* twiddles) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Copy data to shared memory
    __shared__ float2 s_data[512];
    s_data[threadIdx.x] = data[idx];
    __syncthreads();

    // Perform IFFT using radix-2 decimation-in-time algorithm
    for (int m = 2; m <= n; m <<= 1) {
        int half_m = m / 2;
        for (int k = threadIdx.x; k < n; k += m) {
            float2 t = s_data[k + half_m];
            s_data[k + half_m] = c_mul(t, twiddles[(k * m) >> 1]);
        }
    }

    // Copy back to global memory
    data[idx + 1] = s_data[threadIdx.x]; // Out-of-bounds write here
}
