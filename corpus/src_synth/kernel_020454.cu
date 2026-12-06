// task: Compute MP2 energy (E_MP2 = sum_i_j_a_b (ia|jb)^2 / (e_i+e_j-e_a-e_b)), shared memory for intermediates, float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ijkab: input tensors of dimensions (nij,nab), ia: energy tensor of dimensions (nij,1), jb: energy tensor of dimensions (nab,1)
// bounds: nij, nab are positive integers
// launch: gridDim.x * blockDim.x >= nij * nab

__device__ float shared_memory[256];

extern "C" __global__ void kernel_entry(const float* ijkab, const float* ia, const float* jb, float* E_MP2, int nij, int nab) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nij * nab) return;

    int i = idx / nab;
    int j = idx % nab;
    int a = 0; // Assuming a is constant for simplicity
    int b = 0; // Assuming b is constant for simplicity

    __shared__ float shared_ia[256];
    __shared__ float shared_jb[256];

    if (threadIdx.x < nij) {
        shared_ia[threadIdx.x] = ia[threadIdx.x];
    }
    if (threadIdx.x < nab) {
        shared_jb[threadIdx.x] = jb[threadIdx.x];
    }

    // Removed __syncthreads() here
    float energy = ijkab[idx] * ijkab[idx] / (shared_ia[i] + shared_jb[j] - shared_ia[a] - shared_jb[b]);
    E_MP2[0] += energy;

    __syncthreads();
}
