// task: Render Catmull-Rom splines by subdividing into line segments (float3)
// injection_type: oob_write

#include <cuda_runtime.h>

typedef float3 vec3;

__device__ vec3 lerp(vec3 a, vec3 b, float t) {
    return make_float3(
        a.x + t * (b.x - a.x),
        a.y + t * (b.y - a.y),
        a.z + t * (b.z - a.z)
    );
}

__device__ vec3 catmull_rom(vec3 p0, vec3 p1, vec3 p2, vec3 p3, float t) {
    float tt = t * t;
    float ttt = tt * t;
    return make_float3(
        0.5f * (-p0.x + 3.0f * p1.x - 3.0f * p2.x + p3.x) * ttt +
        (2.0f * p0.x - 5.0f * p1.x + 4.0f * p2.x - p3.x) * tt +
        (-p0.x + p2.x) * t +
        2.0f * p1.x,
        0.5f * (-p0.y + 3.0f * p1.y - 3.0f * p2.y + p3.y) * ttt +
        (2.0f * p0.y - 5.0f * p1.y + 4.0f * p2.y - p3.y) * tt +
        (-p0.y + p2.y) * t +
        2.0f * p1.y,
        0.5f * (-p0.z + 3.0f * p1.z - 3.0f * p2.z + p3.z) * ttt +
        (2.0f * p0.z - 5.0f * p1.z + 4.0f * p2.z - p3.z) * tt +
        (-p0.z + p2.z) * t +
        2.0f * p1.z
    );
}

extern "C" __global__ void kernel_entry(vec3* control_points, vec3* output, int num_segments, int num_points) {
    const int point_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_index >= num_points - 2) return;

    float t = static_cast<float>(threadIdx.x) / (blockDim.x - 1);
    vec3 p0 = control_points[point_index];
    vec3 p1 = control_points[point_index + 1];
    vec3 p2 = control_points[point_index + 2];
    vec3 p3 = control_points[point_index + 3];

    output[point_index * num_segments] = lerp(p0, p1, t);
    for (int segment = 1; segment < num_segments; ++segment) {
        t += 1.0f / num_segments;
        // Out-of-bounds write
        output[(point_index + 1) * num_segments + segment] = catmull_rom(p0, p1, p2, p3, t);
    }
}
