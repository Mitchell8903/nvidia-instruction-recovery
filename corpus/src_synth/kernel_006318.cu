// task: Update particle positions with friction on a surface (float, project velocity onto tangent plane)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos - float* 3D position of particles
//         vel - float* 3D velocity of particles
//         normal - const float* 3D surface normal at each particle
// bounds: pos, vel have n elements; normal has n/3 elements (n is multiple of 3)
// launch: block size = (1, 1, 1); grid size = (n/32, 1, 1)
extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* normal, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n / 3) return;
    
    __shared__ float s_normal[3];
    if (threadIdx.x < 3) s_normal[threadIdx.x] = normal[i * 3 + threadIdx.x];
    __syncthreads();
    
    float v_dot_n = vel[i * 3] * s_normal[0] +
                    vel[i * 3 + 1] * s_normal[1] +
                    vel[i * 3 + 2] * s_normal[2];
                    
    vel[i * 3] -= v_dot_n * s_normal[0];
    vel[i * 3 + 1] -= v_dot_n * s_normal[1];
    vel[i * 3 + 2] -= v_dot_n * s_normal[2];
    
    pos[i * 3] += vel[i * 3] * 0.9f; // simulate friction
    pos[i * 3 + 1] += vel[i * 3 + 1] * 0.9f;
    pos[i * 3 + 2] += vel[i * 3 + 2] * 0.9f + 1.0f; // out-of-bounds write
}
