// task: Update ray payload with new origin and direction after bounce (float4 new_origin, float4 new_direction, in-place).
// injection_type: war_data_race

// args:   new_origin: New origin of the ray payload (float4)
//         new_direction: New direction of the ray payload (float4)
// bounds: None, operates on global memory.
// launch: Grid-stride loop with no shared memory.

#include <cuda_runtime.h>

__device__ void update_ray_payload(float4* payload, float4 new_origin, float4 new_direction) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *payload = make_float4(new_origin.x, new_origin.y, new_origin.z, new_origin.w);
        __syncthreads(); // Ensure read is complete before proceeding
        float len = sqrtf(new_direction.x * new_direction.x + new_direction.y * new_direction.y + new_direction.z * new_direction.z);
        if (len > 1e-6) {
            payload[1] = make_float4(new_direction.x / len, new_direction.y / len, new_direction.z / len, new_direction.w);
        } else {
            payload[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); // Handle invalid direction vector
        }
    }
}

extern "C" __global__ void kernel_entry(float4* payload, float4 new_origin, float4 new_direction) {
    update_ray_payload(payload + blockIdx.x * blockDim.x + threadIdx.x, new_origin, new_direction);
}
