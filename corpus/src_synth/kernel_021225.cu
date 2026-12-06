// task: Apply a fixed rotation to agent's 2D observation (float, int8)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float2 rotatePoint(float2 point, float angle) {
    float rad = angle * (3.14159265f / 180.0f);
    return make_float2(
        point.x * cos(rad) - point.y * sin(rad),
        point.x * sin(rad) + point.y * cos(rad)
    );
}

extern "C" __global__ void kernel_entry(float* observations, int agent_count, int observation_width, float rotation_angle) {
    int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= agent_count) return;

    for (int y = 0; y < observation_width; ++y) {
        for (int x = 0; x < observation_width; ++x) {
            float2 point = make_float2(x, y);
            point = rotatePoint(point, rotation_angle);

            int new_x = __float2int_rd(point.x);
            int new_y = __float2int_rd(point.y);

            if (new_x >= 0 && new_x < observation_width && new_y >= 0 && new_y < observation_width) {
                observations[agent_idx * observation_width * observation_width + y * observation_width + x] = observations[agent_idx * observation_width * observation_width + new_y * observation_width + new_x];
            }
        }
    }

    __syncthreads(); // Introduce barrier divergence by moving the barrier inside a conditional branch
}
