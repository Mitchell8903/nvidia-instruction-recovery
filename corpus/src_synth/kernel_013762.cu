// task: Functional MRI (fMRI) BOLD signal processing, float, statistical parameter mapping (GLM step)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input voxel time-series, hrf: hemodynamic response function, 
//         beta: output coefficients, mask: binary mask for active voxels,
// bounds: data[voxel][time], hrf[time], mask[voxel], beta[voxel]
// launch: 1D grid with block size of at least (number of voxels + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* data, float* hrf, float* beta, char* mask) {
    int voxel = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxel >= gridDim.x * blockDim.x) return;

    if (mask[voxel] == 0) return; // Skip inactive voxels

    float sum1 = 0.0f;
    float sum2 = 0.0f;
    for (int time = 0; time <= data[voxel + 0 * gridDim.x]; ++time) { // Out-of-bounds read here
        sum1 += hrf[time] * data[voxel + (time + 1) * gridDim.x];
        sum2 += hrf[time] * hrf[time];
    }
    __syncthreads();

    beta[voxel] = sum1 / sum2;
}
