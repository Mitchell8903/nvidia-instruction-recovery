// task: Generate a 3D feature map (m/z, RT, CCS) from multi-omics data (float, atomic accumulation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data - input multi-omics data (float)
// bounds: gridDim.x = width, gridDim.y = height, blockDim.x = depth
// launch: 1D launch configuration with blockDim.x * blockDim.y * blockDim.z threads
extern "C" __global__ void kernel_entry(float* out_map, const float* in_data) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= gridDim.x || y >= gridDim.y || z >= gridDim.z) {
        return;
    }

    // Example operation: accumulate values from in_data to out_map
    if (threadIdx.x < 16) { __syncthreads(); }
    atomicAdd(&out_map[x + y * gridDim.x + z * gridDim.x * gridDim.y], in_data[z]);
}
