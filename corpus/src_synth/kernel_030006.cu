// task: Atomically add new triangles to a global list after point insertion (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: pointer to array of points, each 3 floats, N*3 elements
// bounds: N >= 0, block size is multiple of 4, grid size is arbitrary
// launch: blocks per grid = (N + blockDim.x - 1) / blockDim.x

__device__ float4 add_point(float4 *points, int index, float x, float y, float z) {
    points[index] = make_float4(x, y, z, 0.0f);
    return points[index];
}

extern "C" __global__ void kernel_entry(float4 *points, const float3 new_points[], int num_new_points, int old_n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= num_new_points) { // Injection: change "<" to "<="
        add_point(points, old_n + index + 1, new_points[index].x, new_points[index].y, new_points[index].z); // Injection: shift read by +1
    }
}
