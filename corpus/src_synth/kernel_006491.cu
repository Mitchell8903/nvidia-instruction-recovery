// task: Find global bounding box of all particles (float3 min/max).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float3* particles - input array of particles
// bounds: particles is not null, particles has at least 1 element
// launch: grid size and block size are arbitrary, threads should be more than the number of particles

__device__ float3 min3(float3 a, float3 b) {
    return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}

__device__ float3 max3(float3 a, float3 b) {
    return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}

extern "C" __global__ void kernel_entry(float3* particles, int count, float3* min_out, float3* max_out) {
    extern __shared__ float sdata[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= count) return;

    float3 particle = particles[idx];
    sdata[threadIdx.x] = particle.x;  // Write to shared memory
    sdata[blockDim.x + threadIdx.x] = particle.y;  // Write to shared memory
    sdata[2 * blockDim.x + threadIdx.x] = particle.z;  // Write to shared memory

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = fminf(sdata[threadIdx.x], sdata[threadIdx.x + s]);
            sdata[blockDim.x + threadIdx.x] = fminf(sdata[blockDim.x + threadIdx.x], sdata[blockDim.x + threadIdx.x + s]);
            sdata[2 * blockDim.x + threadIdx.x] = fminf(sdata[2 * blockDim.x + threadIdx.x], sdata[2 * blockDim.x + threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard
    min_out[blockIdx.x] = make_float3(sdata[0], sdata[blockDim.x], sdata[2 * blockDim.x]);
    max_out[blockIdx.x] = make_float3(sdata[1], sdata[blockDim.x + 1], sdata[2 * blockDim.x + 1]);
}
