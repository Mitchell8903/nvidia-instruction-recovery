// task: Reduce gBest position (float) on a spherical coordinate system.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: positions of particles in spherical coordinates (r, theta, phi)
// bounds: pos is accessible with bounds [0, num_particles), r > 0, 0 <= theta < pi, 0 <= phi < 2*pi
// launch: grid-stride loop over particles

__device__ float reduce_distance(float3 a, float3 b) {
    return sqrtf(powf(a.x - b.x, 2) + powf(a.y - b.y, 2) + powf(a.z - b.z, 2));
}

extern "C" __global__ void kernel_entry(float* gBest, float* pos, long long num_particles) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_particles) return;

    float3 current_pos = {pos[tid * 3], pos[tid * 3 + 1], pos[tid * 3 + 2]};
    float min_distance = gBest[tid];
    for (long long i = tid; i <= num_particles; i += gridDim.x * blockDim.x) { // Out-of-bounds write
        if (i == tid) continue;
        float distance = reduce_distance(current_pos, {pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]});
        if (distance < min_distance) {
            min_distance = distance;
        }
    }

    __shared__ float shared_min[256];
    int idx = threadIdx.x;
    shared_min[idx] = min_distance;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_min[idx] = fminf(shared_min[idx], shared_min[idx + s]);
        }
        __syncthreads();
    }

    if (idx == 0) {
        gBest[tid] = shared_min[0];
    }
}
