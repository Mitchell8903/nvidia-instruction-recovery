// task: Total Variation (TV) norm calculation, double, 3D, per-voxel
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double calc_diff(const double* data, int idx, int dim0, int dim1, int dim2) {
    double diff = 0;
    if (idx + dim0 < dim0 * dim1 * dim2) diff += fabs(data[idx] - data[idx + dim0]);
    if (idx + dim1 < dim0 * dim1 * dim2) diff += fabs(data[idx] - data[idx + dim1]);
    if (idx + dim2 < dim0 * dim1 * dim2) diff += fabs(data[idx] - data[idx + dim2]);
    return diff;
}

extern "C" __global__ void kernel_entry(const double* input, double* output, int dim0, int dim1, int dim2) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim0 * dim1 * dim2) {
        output[idx] = calc_diff(input, idx, dim0, dim1, dim2);
    }
}
