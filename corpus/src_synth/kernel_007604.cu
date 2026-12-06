// task: Compute new velocities for particles, writing to `half` precision arrays
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pCount(int): Number of particles, dt(float): Time step, vel(char*): Velocity array, pos(char*): Position array, acc(char*): Acceleration array
// bounds: 0 <= i < pCount, -1.0f <= x,y,z <= 1.0f for all velocities and positions, -1.0f <= ax,ay,az <= 1.0f for all accelerations
// launch: gridDim.x * blockDim.x >= pCount

__device__ __forceinline__ float3 load_vec(char* ptr) {
    return make_float3(((float*)ptr)[0], ((float*)ptr)[1], ((float*)ptr)[2]);
}

__device__ __forceinline__ void store_vec(float3 vec, char* ptr) {
    ((float*)ptr)[0] = vec.x;
    ((float*)ptr)[1] = vec.y;
    ((float*)ptr)[2] = vec.z;
}

extern "C" __global__ void kernel_entry(int pCount, float dt, char* vel, char* pos, char* acc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pCount) return;

    float3 velocity = load_vec(vel + i * 12);
    float3 position = load_vec(pos + i * 12);
    float3 acceleration = load_vec(acc + i * 12);

    // Update velocity using Euler's method
    velocity.x += dt * acceleration.x;
    velocity.y += dt * acceleration.y;
    velocity.z += dt * acceleration.z;

    store_vec(velocity, vel + (i * 12) + 12);  // Out-of-bounds write: i*12 + 12 instead of i*12
}
