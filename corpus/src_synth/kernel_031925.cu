// task: Apply local speed adjustments based on road curvature (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   road_curvature: float, speed_limit: float, adjustment_factor: float
// bounds: None
// launch: Grid-stride loop over a 1D array of road curvatures

extern "C" __global__ void kernel_entry(float* road_curvature, float* adjusted_speeds, float speed_limit, float adjustment_factor) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    const long long num_elements = gridDim.x * blockDim.x;

    while (index < num_elements) {
        float curvature = road_curvature[index];
        if (curvature != 0.0f) {
            float adjustment = adjustment_factor * curvature;
            adjusted_speeds[index] = speed_limit - adjustment; // WAW race here
            if (adjusted_speeds[index] < 10.0f) {
                adjusted_speeds[index] = 10.0f; // Minimum speed
            }
        } else {
            adjusted_speeds[index] = speed_limit;
        }
        __syncthreads();
        index += blockDim.x * gridDim.x;
    }
}
