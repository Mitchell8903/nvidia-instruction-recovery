// task: Compute the specific volume (1/density) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   density: input float array representing densities
// bounds: positive grid size, density array is accessible within bounds
// launch: any valid grid/block configuration
extern "C" __global__ void kernel_entry(float* density) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_density[256];
    shared_density[threadIdx.x] = density[idx];
    __syncthreads();

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    float specific_volume = 1.0f / shared_density[threadIdx.x];
    density[idx] = specific_volume;
}
