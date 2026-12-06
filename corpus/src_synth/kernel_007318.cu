// task: Apply a constant pressure boundary condition (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ptr_to_data: pointer to the data array
// bounds: data has at least size of grid dimensions in x and y directions
// launch: 2D launch with x and y blocks

extern "C" __global__ void kernel_entry(float* ptr_to_data, int width, float pressure) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;
    
    if (idx >= 0 && idx < width * width) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        ptr_to_data[idx] += pressure;
    }
}
