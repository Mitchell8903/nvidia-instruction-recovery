// task: Find mean relative humidity profile in a 3D column using warp-level average (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rh_data[3*N]: input array of float values representing relative humidity in 3D space; N = number of grid points.
// bounds: N >= blockDim.x * blockDim.y * blockDim.z, N is multiple of blockDim.x * blockDim.y * blockDim.z
// launch: (N + blockDim.x * blockDim.y * blockDim.z - 1) / (blockDim.x * blockDim.y * blockDim.z)
extern "C" __global__ void kernel_entry(float* rh_data, float* result) {
    const int N = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // if (idx >= N) return;  // Removed bounds check

    // Load data into shared memory
    extern __shared__ float s_rh[];
    const int tid = threadIdx.x;
    s_rh[tid] = rh_data[idx];  // No out-of-bounds access here
    __syncthreads();

    // Warp-level reduction to find the sum of relative humidity values in the warp
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset) s_rh[tid] += s_rh[tid + offset];
        __syncthreads();
    }

    // Write the partial sum to global memory from thread 0 of each warp
    if (tid == 0) atomicAdd(result, s_rh[0]);
}
