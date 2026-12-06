// task: Calculate curvature of a 2D path segment (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_path: pointer to array of float points [x0, y0, x1, y1, ..., xn, yn]
// bounds: input_path has at least 4 elements (2 points)
// launch: at least 1 block with 2 threads
extern "C" __global__ void kernel_entry(const float* input_path, float* output_curvature) {
    const int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < 2) return;

    const int num_points = input_path[0];
    if (num_points < 4 || index >= num_points) return;

    const int i = index - 1;
    const float x0 = input_path[(i - 1) * 2 + 0];
    const float y0 = input_path[(i - 1) * 2 + 1];
    const float x1 = input_path[i * 2 + 0];
    const float y1 = input_path[i * 2 + 1];
    const float x2 = input_path[(i + 1) * 2 + 0];
    const float y2 = input_path[(i + 1) * 2 + 1];

    const float dx0 = x1 - x0;
    const float dy0 = y1 - y0;
    const float dx1 = x2 - x1;
    const float dy1 = y2 - y1;

    const float numerator = abs(dx0 * dy1 - dx1 * dy0);
    const float denominator = pow(dx0 * dx0 + dy0 * dy0, 1.5f);

    if (denominator == 0) {
        output_curvature[index] = 0;
    } else {
        output_curvature[index] = numerator / denominator;
    }
}
