// task: Compute a histogram of local point densities (float, atomic add to density bins)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: pointer to input float array of point coordinates
// bounds: points is at least size gridDim.x * blockDim.x
// launch: threads per block, grid size matches input data

__device__ __forceinline__ int get_bin(float point, float bin_size) {
    return static_cast<int>(point / bin_size);
}

extern "C" __global__ void kernel_entry(const float* points, int num_points, float bin_size, int* density_bins) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const float point = points[idx];
    const int bin = get_bin(point, bin_size);

    // bounds check
    if (bin < 0 || bin >= blockDim.x) return;

    // oob read vulnerability
    const int oob_index = bin + 1;
    atomicAdd(&density_bins[oob_index], 1);
}
