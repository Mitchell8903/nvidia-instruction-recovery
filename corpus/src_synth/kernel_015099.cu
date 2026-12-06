// task: Perform track fitting using a Kalman smoother (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x_data: input data points x coordinates
// bounds: x_data is not empty
// launch: dynamic grid and block size based on number of points
extern "C" __global__ void kernel_entry(const float* x_data, const float* y_data, const float* z_data, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long total_points = (long long)x_data[0];
    
    if (idx >= total_points) return;

    // Perform track fitting using Kalman smoother
    // This is a placeholder for the actual Kalman smoothing logic
    float x_fit = 0.0f, y_fit = 0.0f, z_fit = 0.0f;
    output[idx] = x_fit; // Replace with actual fit result

    // Introduce out-of-bounds read vulnerability
    float oob_value = y_data[idx + 1]; // Read from the next element
}
