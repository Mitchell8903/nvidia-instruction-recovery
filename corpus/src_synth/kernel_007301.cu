// task: Calculate the magnitude of the velocity vector (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* v_x, float* v_y, float* v_z, float* magnitudes, int num_vectors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_vectors) {
        return;
    }
    
    float x = v_x[idx];
    float y = v_y[idx];
    float z = v_z[idx];
    
    // Injected WAW data race
    magnitudes[idx] = x;  // Plain non-atomic write instead of atomic operation
    
    magnitudes[idx] = y;  // Another plain non-atomic write to the same address
}
