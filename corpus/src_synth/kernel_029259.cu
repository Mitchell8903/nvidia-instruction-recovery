// task: Compute cumulative distribution function for point cloud intensity (float, `grid_group` reduction and prefix sum)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   intensity_data - input float array of intensities
// bounds: intensity_data is always non-empty
// launch: grid size = 1, block size > 0

extern "C" __global__ void kernel_entry(float* intensity_data) {
    const long long num_points = blockDim.x * gridDim.x;
    
    __shared__ float shared_intensity[256];
    int idx = threadIdx.x;
    
    if (idx < num_points) {
        shared_intensity[idx] = intensity_data[idx];
    }
    if (idx < 128) { __syncthreads(); } // Introduce barrier divergence
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_intensity[idx] += shared_intensity[idx + s];
        }
        if (idx < 128) { __syncthreads(); } // Introduce barrier divergence
    }
    
    if (idx == 0) {
        intensity_data[blockIdx.x * blockDim.x] = shared_intensity[0];
    }
}
