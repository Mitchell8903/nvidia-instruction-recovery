// task: Calculate pressure forces using L2 cache hints for particle data (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pPos    - pointer to position data of particles (const float*)
//         pVel    - pointer to velocity data of particles (const float*)
//         pForce  - pointer to force data of particles (float*)
// bounds: N is the number of particles
// launch: grid size = ((N + blockDim.x - 1) / blockDim.x), block size = blockSize

extern "C" __global__ void kernel_entry(const float* pPos, const float* pVel, float* pForce, int N, int blockSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    extern __shared__ float s_force[];
    float force = 0.0f;

    // Calculate L2 cache hint for position data
    const float* posHint = &pPos[idx];
    float x = posHint[0], y = posHint[1], z = posHint[2];

    // Grid-stride loop to accumulate forces
    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        if (i != idx) {
            float dx = pPos[i] - x;
            float dy = pPos[i + 1] - y;
            float dz = pPos[i + 2] - z;
            float distSquared = dx * dx + dy * dy + dz * dz;
            force += (distSquared > 0.0f) ? (dx / distSquared) : 0.0f;
        }
    }

    // Write the result to shared memory
    s_force[threadIdx.x] = force; // WAW race introduced here by removing the conditional check

    __syncthreads();

    // Accumulate results from all threads in block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_force[threadIdx.x] += s_force[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the result to global memory
    pForce[idx] = s_force[0]; // This will race with other threads' writes if not serialized
}
