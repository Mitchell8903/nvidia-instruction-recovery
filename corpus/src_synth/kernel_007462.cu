// task: Calculate the drag coefficient for a specific geometry (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* drag_coefficient, float* geometry_data, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_elements) return;

    // Example calculation: simple average of geometry data
    float sum = 0.0f;
    for (int i = 0; i <= num_elements; ++i) {  // Out-of-bounds write here
        sum += geometry_data[i];
    }
    
    drag_coefficient[idx] = sum / num_elements;
}
