// task: Float 1D MUSIC algorithm for DOA estimation (eigenvalue decomposition per block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input signal, n: number of elements, m: number of eigenvalues, out: output array
// bounds: n > 0, m > 0, n % 32 == 0
// launch: (n / 32 + 1) x (m + 1)
extern "C" __global__ void kernel_entry(float* in, int n, int m, float* out) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long idx = bid * 32 + tid;

    if (idx >= n) return;

    extern __shared__ float shared_in[];
    shared_in[tid] = in[idx];
    __syncthreads();

    if (tid < m) {
        float eigenvalue = 0.0f;
        for (int i = 0; i < 32; ++i) {
            eigenvalue += shared_in[i] * shared_in[(i + tid) % 32]; // OOB READ: change to (i + tid + 1) % 32
        }
        out[bid * m + tid] = eigenvalue;
    }

    __syncthreads();
}
