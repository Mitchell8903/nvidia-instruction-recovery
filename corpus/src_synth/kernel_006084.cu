// task: Batched permutation of binary vectors for McEliece.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input binary vectors (char*), out: output binary vectors (char*), perm: permutation indices (int*), n: length of each vector, batch_size: number of vectors
// bounds: 0 <= in[i], out[i] <= 1 for all i; 0 <= perm[i] < n for all i; n > 0; batch_size > 0
// launch: blockIdx.x = batch index; blockDim.x = warp size (32)
extern "C" __global__ void kernel_entry(char* in, char* out, int* perm, int n, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * batch_size) return;

    const int vec_idx = idx / n;
    const int bit_idx = idx % n;
    const int new_bit_idx = perm[bit_idx];

    const int in_offset = vec_idx * n;
    const int out_offset = vec_idx * n;

    __syncthreads();

    char* in_vec = &in[in_offset];
    char* out_vec = &out[out_offset];

    __syncthreads();

    if (new_bit_idx < n) {
        out_vec[new_bit_idx] = in_vec[bit_idx]; // Removed the if (threadIdx.x == 0) guard
    }

    __syncthreads();
}
