// task: Render Bézier curves by subdividing into line segments (float2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   control_points: Array of control points for the Bézier curve, float2 array, length >= 4
// bounds: control_points[0] is the start point, control_points[length-1] is the end point, length is at least 4
// launch: grid_size and block_size can vary

extern "C" __global__ void kernel_entry(float2* const output, const float2* const control_points, const int num_control_points) {
    const int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index >= num_control_points - 1) return;

    const float t = static_cast<float>(index) / (num_control_points - 2);
    for (int i = 0; i < 3; ++i) {
        const float u = 1.0f - t;
        const float b_i_0 = u * u * u;
        const float b_i_1 = 3.0f * u * u * t;
        const float b_i_2 = 3.0f * u * t * t;
        const float b_i_3 = t * t * t;

        output[index + i] = make_float2(
            b_i_0 * control_points[0].x + b_i_1 * control_points[i + 1].x +
                b_i_2 * control_points[i + 2].x + b_i_3 * control_points[num_control_points - 1].x,
            b_i_0 * control_points[0].y + b_i_1 * control_points[i + 1].y +
                b_i_2 * control_points[i + 2].y + b_i_3 * control_points[num_control_points - 1].y
        );
    }
}
