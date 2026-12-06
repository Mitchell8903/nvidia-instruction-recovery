// task: Calculate `float` fluid-solid interaction forces using `shared` memory for material properties
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - position of fluid particles [N floats], 
//        vel - velocity of fluid particles [N floats], 
//        props - material properties of solid objects [M floats],
//        N - number of fluid particles,
//        M - number of solid objects
// bounds: 0 <= i < N for pos, vel
//         0 <= j < M for props
// launch: grid stride loop over fluid particles

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* props, int N, int M) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float f_x = 0.0f, f_y = 0.0f, f_z = 0.0f;

    #pragma unroll
    for (int j = 0; j < M; ++j) {
        // Compute distance and force components here
        // Example:
        float dx = pos[idx*3] - props[j*3];
        float dy = pos[idx*3+1] - props[j*3+1];
        float dz = pos[idx*3+2] - props[j*3+2];
        float r_squared = dx*dx + dy*dy + dz*dz;
        if (r_squared > 0.0f) {
            f_x += dx / r_squared;
            f_y += dy / r_squared;
            f_z += dz / r_squared;
        }
    }

    // Remove the syncthreads() barrier
    // __syncthreads();

    vel[idx*3] += f_x;
    vel[idx*3+1] += f_y;
    vel[idx*3+2] += f_z;
}
