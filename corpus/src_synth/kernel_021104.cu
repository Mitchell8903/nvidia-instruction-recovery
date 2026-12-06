// task: Compute Manhattan distance between two 2D points (int, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* x1, int* y1, float* x2, float* y2, float* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 1) return; // Only compute for the first element
    
    __shared__ float shared_x1, shared_y1;
    __shared__ int shared_x2, shared_y2;
    
    shared_x1 = *x1;
    shared_y1 = *y1;
    // Remove the syncthreads here
    shared_x2 = *x2;  // Swap with the line below
    shared_y2 = *y2;  // Swap with the line above
    
    __syncthreads();
    
    float manhattan_distance = abs(shared_x2 - shared_x1) + abs(shared_y2 - shared_y1);
    *result = manhattan_distance;
}
