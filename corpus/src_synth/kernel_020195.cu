// task: Update dislocation line elements based on curvature (float, finite difference)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dislocation_line_elements: pointer to dislocation line elements (float*), num_elements: number of elements (int)
// bounds: 0 <= i < num_elements
// launch: grid-stride loop with block size equal to the number of elements

__device__ float calculate_curvature(float prev, float curr, float next) {
    return (next - 2 * curr + prev) / (curr - prev);
}

extern "C" __global__ void kernel_entry(float* dislocation_line_elements, int num_elements) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_elements) {
        if (i == 0) {
            // Handle boundary case for first element
            float curvature = calculate_curvature(dislocation_line_elements[num_elements - 1], dislocation_line_elements[i], dislocation_line_elements[i + 1]);
            dislocation_line_elements[i] += curvature;
        } else if (i == num_elements - 1) {
            // Handle boundary case for last element
            float curvature = calculate_curvature(dislocation_line_elements[i - 1], dislocation_line_elements[i], dislocation_line_elements[0]);
            dislocation_line_elements[i] += curvature;
        } else {
            // General case
            float curvature = calculate_curvature(dislocation_line_elements[i - 1], dislocation_line_elements[i], dislocation_line_elements[i + 1]);
            dislocation_line_elements[i + 1] += curvature; // Out-of-bounds write here
        }
    }
}
