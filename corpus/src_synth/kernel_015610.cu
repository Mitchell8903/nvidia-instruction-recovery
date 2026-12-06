// task: Diagnose `float` soil moisture availability for vegetation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   f_moisture : [0.0, 1.0] - Current soil moisture content
// bounds: gridDim.x * blockDim.x <= 1024
// launch: 1 block per pixel

__device__ float calculate_vegetation_availability(float f_moisture) {
    if (f_moisture < 0.3f)
        return 0.0f;
    else if (f_moisture >= 0.7f)
        return 1.0f;
    else
        return (f_moisture - 0.3f) / 0.4f;
}

extern "C" __global__ void kernel_entry(float* f_output, const float* f_moisture, int n_pixels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_pixels)
        return;

    // Missing sync: race condition here
    f_output[idx] = calculate_vegetation_availability(f_moisture[idx]);
}
