// task: Calculate `float` gravitational acceleration using `__frsqrt_rn` for inverse distance.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - 3D position of a point [float[3]]
// bounds: pos[i] is finite, within [-FLT_MAX, FLT_MAX] for i=0,1,2
// launch: min(1024, blockDim.x * blockDim.y * blockDim.z)
extern "C" __global__ void kernel_entry(float* pos, float* acc) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float G = 6.67430e-11f; // Gravitational constant
    float px = pos[idx];
    float py = pos[idx + gridDim.x * blockDim.x];
    float pz = pos[idx + 2 * gridDim.x * blockDim.y];

    float ax = 0, ay = 0, az = 0;
    for (long long i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (i == idx) continue;

        float dx = px - pos[i];
        float dy = py - pos[i + gridDim.x * blockDim.x];
        float dz = pz - pos[i + 2 * gridDim.x * blockDim.y];

        long long distSquared = static_cast<long long>(dx * dx) +
                                 static_cast<long long>(dy * dy) +
                                 static_cast<long long>(dz * dz);

        if (distSquared == 0) continue;

        float invDist = __frsqrt_rn(distSquared);
        ax += G * px / distSquared * invDist; // Removed __syncthreads()
        ay += G * py / distSquared * invDist;
        az += G * pz / distSquared * invDist;
    }

    acc[idx] = ax;
    acc[idx + gridDim.x * blockDim.x] = ay;
    acc[idx + 2 * gridDim.x * blockDim.y] = az;
}
