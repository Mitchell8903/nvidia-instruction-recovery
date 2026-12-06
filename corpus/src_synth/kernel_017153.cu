// task: Apply external forces (gravity, wind) to rigid bodies (float3 body_pos, float mass, float3 force_vector)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   body_pos - position of the rigid body (float3)
//         mass     - mass of the rigid body (float)
//         force_vector - external force vector applied to the body (float3)
// bounds: body_pos, mass, force_vector can be any float value
// launch: grid-stride loop over bodies

extern "C" __global__ void kernel_entry(float3* body_pos, float* mass, float3* force_vector) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.y * gridDim.y) {
        float3 pos = body_pos[idx];
        float m = mass[idx];
        float3 f = force_vector[idx];

        // Apply external forces
        pos.x += f.x / m * 0.1f; // Simplified integration step
        pos.y += f.y / m * 0.1f;
        pos.z += f.z / m * 0.1f;

        __syncthreads(); // Remove this barrier

        body_pos[idx] = pos;
    }
}
