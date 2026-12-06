// task: Calculate 2D potential temperature anomaly (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input data array of float
// bounds: 0 <= i < width, 0 <= j < height
// launch: grid-stride loop, block size (32, 1)

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data, int width, int height, float base_temp) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int i = idx % width;
        int j = idx / width;

        // Calculate potential temperature anomaly
        float temp_anomaly = in_data[idx] - base_temp;
        out_data[idx] = temp_anomaly;
    }
}
