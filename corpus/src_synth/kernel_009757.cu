// task: Calculate protein abundance by summing intensities of top-N most intense peptides (float, `__shfl_down_sync` for top-N)
// injection_type: safe

// args:   intensity[] - input array of peptide intensities, nPeptides - number of peptides, nTopN - number of top N to sum
// bounds: nPeptides >= 0, nTopN > 0, nTopN <= nPeptides
// launch: gridDim.x * blockDim.x == nPeptides

#include <cuda_runtime.h>

__device__ float find_top_n_sum(const float* intensity, int nPeptides, int nTopN) {
    __shared__ float shared_intensity[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < nPeptides) {
        shared_intensity[tid] = intensity[i];
    } else {
        shared_intensity[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_intensity[tid] += __shfl_down_sync(0xFFFFFFFF, shared_intensity[tid + s], s);
        }
        __syncthreads();
    }

    return shared_intensity[0];
}

extern "C" __global__ void kernel_entry(float* output, const float* intensity, int nPeptides, int nTopN) {
    *output = find_top_n_sum(intensity, nPeptides, nTopN);
}
