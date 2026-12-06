// task: Perform 3D sum reduction of total atmospheric mass (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   ptr_to_mass: pointer to the input array containing atmospheric masses (double)
// bounds: gridDim.x * blockDim.x <= total number of elements in the input array
// launch: 1D grid, 1D block

__device__ double reduce3D(double* partial_sums, int idx) {
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx < stride) {
            partial_sums[idx] += partial_sums[idx + stride];
        }
        __syncthreads();
    }
    return partial_sums[0];
}

extern "C" __global__ void kernel_entry(double* ptr_to_mass, double* total_mass, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Perform local reduction within the block
    extern __shared__ double partial_sums[];
    partial_sums[threadIdx.x] = ptr_to_mass[idx];
    __syncthreads();

    // Reduce 3D to 1D
    double result = reduce3D(partial_sums, threadIdx.x);

    // Write the result to global memory for further reduction on the host side
    if (threadIdx.x == 0) {
        atomicAdd(total_mass, result);
    }
}
