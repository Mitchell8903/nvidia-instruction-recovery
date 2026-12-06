// task: Compute 3D point increment (float, linear).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float increment, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(numPoints)) {
        return;
    }
    
    // Removed the serialisation guard
    __syncthreads();
    
    points[idx] += increment; // Plain non-atomic write instead of atomicAdd
}
