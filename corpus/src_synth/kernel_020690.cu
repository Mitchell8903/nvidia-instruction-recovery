// task: Generate a list of unique integral labels (ijkl) to avoid redundant calculations, int indices.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ijkl - input 4D index
// bounds: i < N, j < M, k < L, l < P
// launch: grid-stride loop with explicit bounds checks

extern "C" __global__ void kernel_entry(int* indices, int N, int M, int L, int P) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)N * M * L * P) return;

    const int i = idx % N;
    const int j = (idx / N) % M;
    const int k = (idx / (N * M)) % L;
    const int l = idx / (N * M * L);

    indices[idx] = (i << 24) | (j << 16) | (k << 8) | l; // WAW race here
}
