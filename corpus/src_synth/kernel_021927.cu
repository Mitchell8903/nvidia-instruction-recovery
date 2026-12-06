// task: Copy int permutation to shared memory and apply cyclic shift mutation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void cyclic_shift(int* __restrict__ perm, int shift, int n) {
    for (int i = 0; i < n; ++i) {
        perm[i] = perm[(i + shift) % n];
    }
}

extern "C" __global__ void kernel_entry(const int* __restrict__ in_perm, int* __restrict__ out_perm, int shift) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = gridDim.x * blockDim.x;

    if (idx >= n) return;

    extern __shared__ int shared_perm[];

    // Load permutation into shared memory
    shared_perm[threadIdx.x] = in_perm[idx];
    // Removed __syncthreads()

    // Apply cyclic shift mutation
    out_perm[idx] = shared_perm[(threadIdx.x + shift) % blockDim.x];

    __syncthreads();
}
