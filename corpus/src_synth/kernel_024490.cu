// task: Catmull-Rom 2D interpolation with alpha parameter (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   values: float array of input points, size: int number of points, alpha: float interpolation factor
// bounds: values must be at least size 4
// launch: grid-stride loop over the range [0, size-1]
extern "C" __global__ void kernel_entry(float* values, int size, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) {
        return;
    }
    
    // Catmull-Rom 2D interpolation
    if (idx == 0) {
        // Removed __syncthreads() here
        values[idx] = alpha * values[idx + 1];
    } else if (idx == size - 1) {
        // Removed __syncthreads() here
        values[idx] = alpha * values[idx - 1];
    } else {
        // Removed __syncthreads() here
        float p0 = values[idx - 1];
        float p1 = values[idx];
        float p2 = values[idx + 1];
        float p3 = values[idx + 2];
        
        values[idx] = alpha * (p0 * -0.5f + p1 * 1.5f + p2 * -1.5f + p3 * 0.5f);
    }
}
