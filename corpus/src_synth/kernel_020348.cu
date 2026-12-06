// task: Generate initial spin configurations with random orientations (float, unit quaternions)
// injection_type: oob_read

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   n: number of quaternions
// bounds: n > 0
// launch: grid stride loop with block size at least 128

__device__ void normalize_quaternion(float4 &q) {
    float norm = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (norm != 0.0f) {
        q.x /= norm;
        q.y /= norm;
        q.z /= norm;
        q.w /= norm;
    }
}

extern "C" __global__ void kernel_entry(int n, float4 *quaternions, curandState *randStates) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    while (idx < n + 1) { // Shift read index by +1
        quaternions[idx].x = curand_uniform(randStates + idx);
        quaternions[idx].y = curand_uniform(randStates + idx);
        quaternions[idx].z = curand_uniform(randStates + idx);
        quaternions[idx].w = curand_uniform(randStates + idx);

        normalize_quaternion(quaternions[idx]);

        idx += blockDim.x * gridDim.x;
    }
}
