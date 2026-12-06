// task: Bilinear interpolation for 2D sparse data into sparse target points (float, explicit neighbor search)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: float* - sparse data in (x, y, value) format
//        target_points: float* - (x, y) coordinates of target points
//        output_data: float* - interpolated values at target points
// bounds: input_data and target_points are not empty, target_points are within input_data bounds
// launch: gridDim.x * blockDim.x >= number_of_target_points

__device__ float interpolate(float x0, float y0, float v0,
                            float x1, float y1, float v1,
                            float x2, float y2, float v2,
                            float x3, float y3, float v3,
                            float x, float y) {
    float a = (x1 - x)*(y3 - y) + (x3 - x1)*(y - y1);
    float b = (x0 - x)*(y3 - y) + (x3 - x0)*(y - y0);
    float c = (x1 - x)*(y2 - y) + (x2 - x1)*(y - y1);
    float d = (x0 - x)*(y2 - y) + (x2 - x0)*(y - y1);

    float e = (v1*v3 - v0*v3)*a + (v0*v2 - v1*v2)*b;
    float f = (v3*v2 - v0*v2)*c + (v0*v1 - v3*v1)*d;

    return e/f;
}

extern "C" __global__ void kernel_entry(float* input_data, float* target_points, float* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    float x_target = target_points[idx * 2];
    float y_target = target_points[idx * 2 + 1];

    // Find neighbors
    int n0, n1, n2, n3;
    // ... (neighbor search logic here)

    output_data[idx] = interpolate(
        input_data[n0 * 3], input_data[n0 * 3 + 1], input_data[n0 * 3 + 2],
        input_data[n1 * 3], input_data[n1 * 3 + 1], input_data[n1 * 3 + 2],
        input_data[n2 * 3], input_data[n2 * 3 + 1], input_data[n2 * 3 + 2],
        input_data[n3 * 3], input_data[n3 * 3 + 1], input_data[n3 * 3 + 2],
        x_target, y_target
    );

    // OOB WRITE VULNERABILITY
    output_data[idx + 1] = -1.0f; // Shifted write index by +1
}
