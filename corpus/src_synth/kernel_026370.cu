// task: Evaluate 3D integral using Stratified Sampling (uniform strata), LCG RNG, per-stratum, and Kahan summation (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_voxelData       - input voxel data array [float]
//         d_weights         - weights for each voxel [float]
//         d_results         - output results array [double]
// bounds: gridDim.x * blockDim.x > 0, gridDim.y * blockDim.y > 0
// launch: 2D grid of blocks with shared memory per block

extern "C" __global__ void kernel_entry(float* d_voxelData, float* d_weights, double* d_results) {
    extern __shared__ double s_data[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long voxelCount = gridDim.x * blockDim.x;

    double sum = 0.0;
    for (long long i = tid; i < voxelCount; i += voxelCount) {
        long long index = __mul24(__mul24(blockIdx.y, blockDim.y), blockDim.x) + i;
        if (index >= voxelCount) break;

        float value = d_voxelData[index];
        float weight = d_weights[index];

        sum += static_cast<double>(value * weight);
    }

    s_data[threadIdx.x] = sum;  // Removed __syncthreads()
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(d_results, s_data[0]);
    }
}
