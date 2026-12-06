// task: Calculate pressure and store to `double` precision array
// injection_type: safe

#include <cuda_runtime.h>

// args:   p_out: output double precision array for pressure
// bounds: grid size must be at least 1x1, block size must be a multiple of the number of points per thread
// launch: gridDim.x * blockDim.x >= number_of_points

__device__ double calculate_pressure(int point_id) {
    // Dummy calculation, replace with actual pressure calculation logic
    return static_cast<double>(point_id);
}

extern "C" __global__ void kernel_entry(double* p_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        double pressure = calculate_pressure(idx);
        p_out[idx] = pressure;
    }
}
