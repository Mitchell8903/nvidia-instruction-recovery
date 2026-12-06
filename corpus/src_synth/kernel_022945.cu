// task: Reduce gBest position (double) using a custom reduction predicate for multi-criteria.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gBestPositions: pointer to global best positions array [double*], nParticles: number of particles [int], criteriaWeights: weights for each criterion [double*]
// bounds: nParticles > 0, criteriaWeights is valid for all particle indices
// launch: min(nParticles, block_size) x grid_size threads

__device__ __forceinline__ bool custom_reduce_predicate(double a, double b, const double* weights) {
    return (a * weights[0] < b * weights[1]);
}

extern "C" __global__ void kernel_entry(double* gBestPositions, int nParticles, double* criteriaWeights) {
    extern __shared__ double s_best[];
    const int idx = threadIdx.x;
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (idx < nParticles) {
        s_best[idx] = gBestPositions[global_idx];
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx < stride && idx + stride < nParticles) {
            s_best[idx] = custom_reduce_predicate(s_best[idx], s_best[idx + stride], criteriaWeights);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (idx == 0) {
        gBestPositions[blockIdx.x] = s_best[0];
    }
}
