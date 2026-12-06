// task: Clip 3D temperature values to a valid range in-place (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   temp_data: pointer to the 3D temperature data, float *
// bounds: gridDim.x * blockDim.x gives total number of elements to clip.
// launch: 1D grid with each thread clipping one element

extern "C" __global__ void kernel_entry(float* temp_data) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (index >= gridDim.x * blockDim.x) return;

    // Clip temperature value to range [0, 100]
    const float min_val = 0.0f;
    const float max_val = 100.0f;
    temp_data[index] = fmaxf(min_val, fminf(temp_data[index], max_val));
}
