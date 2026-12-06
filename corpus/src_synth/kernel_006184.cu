// task: Calculate angular momentum of a rigid body (float, `L = I * omega`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   M - mass of the rigid body (float), Ixx, Iyy, Izz - moments of inertia (float), omegaX, omegaY, omegaZ - angular velocities (float)
// bounds: None
// launch: Any grid/block size

__device__ float calculate_angular_momentum(float Ixx, float Iyy, float Izz, float omegaX, float omegaY, float omegaZ) {
    return Ixx * omegaX + Iyy * omegaY + Izz * omegaZ;
}

extern "C" __global__ void kernel_entry(float* result, float M, float Ixx, float Iyy, float Izz, float omegaX, float omegaY, float omegaZ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 2) { // Introduce divergence
        __syncthreads(); // Barrier inside the divergent branch
    }
    if (idx == 0) {
        float angular_momentum = calculate_angular_momentum(Ixx, Iyy, Izz, omegaX, omegaY, omegaZ);
        result[0] = M * angular_momentum;
    }
}
