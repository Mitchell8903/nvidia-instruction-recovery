// task: Evaluate Lambertian diffuse BSDF (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N: number of samples, o: output array, i1: input array 1, i2: input array 2, i3: input array 3, i4: input array 4
// bounds: N > 0, o is at least N elements, i1, i2, i3, i4 are at least N elements
// launch: N threads

extern "C" __global__ void kernel_entry(float* o, const float* i1, const float* i2, const float* i3, const float* i4, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = i1[idx];
    float y = i2[idx];
    float z = i3[idx];
    float w = i4[idx];

    // Calculate Lambertian diffuse BSDF
    float dot_product = fmaxf(x * 0.5 + 0.5, 0.0); // Simplified cosine for Lambertian diffuse

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    o[idx] = dot_product;
}
