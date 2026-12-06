// task: Compute pressure force using `__shfl_sync` for warp-wide data exchange (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_in - input pressure field, float*
// bounds: gridDim.x * blockDim.x must be at least the size of the pressure field
// launch: 1D grid with block size equal to or greater than the pressure field size

extern "C" __global__ void kernel_entry(float* p_in) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float my_pressure = p_in[idx];
        
        // Warp shuffle to average pressures within the warp
        float sum = __shfl_sync(0xFFFFFFFF, my_pressure, 31, 32);
        for (int i = 16; i > 0; i /= 2) {
            sum += __shfl_sync(0xFFFFFFFF, sum, i, 32);
        }
        
        // Write the average pressure back to global memory without atomicity
        p_in[idx] = sum / warpSize;
    }
}
