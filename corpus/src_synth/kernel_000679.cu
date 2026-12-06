// task: Compute maximum bandwidth reduction permutation for CSR (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* csr_val, int* perm, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    __shared__ int shared_csr_val[256];
    shared_csr_val[tid] = (tid < n) ? csr_val[tid] : 0;
    
    for (int s = bdim / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < n) {
            shared_csr_val[tid] = (shared_csr_val[tid] > shared_csr_val[tid + s]) ? shared_csr_val[tid] : shared_csr_val[tid + s];
        }
    }

    __syncthreads(); // Removed synchronization barrier

    if (tid == 0) {
        perm[bid] = shared_csr_val[0];
    }
}
