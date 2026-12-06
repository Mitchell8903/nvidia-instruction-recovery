// task: JFA propagation step with boundary condition handling (float, clamp to edge).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input data array of floats
// bounds: in_data is a 2D array of size width x height
// launch: grid stride loop, linear index, bounds checked

__device__ float clamp_to_edge(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        // Define boundary conditions
        float top = (y > 0) ? in_data[idx - width] : in_data[idx];
        float bottom = (y < height - 1) ? in_data[idx + width] : in_data[idx];
        float left = (x > 0) ? in_data[idx - 1] : in_data[idx];
        float right = (x < width - 1) ? in_data[idx + 2] : in_data[idx]; // OOB READ

        // Perform JFA propagation
        float result = clamp_to_edge((top + bottom + left + right) / 4.0f, -1.0f, 1.0f);

        out_data[idx] = result;
    }
}
