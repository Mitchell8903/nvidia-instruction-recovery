// task: CEM convert Spherical to Cartesian coordinates (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sph_coords: pointer to input spherical coordinates (float)
// bounds: sph_coords is a valid pointer; no explicit bounds on data size
// launch: grid-stride loop, any positive block size

extern "C" __global__ void kernel_entry(float* sph_coords) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 3) return;

    float theta = sph_coords[idx];
    float phi   = sph_coords[3 + idx];

    float x = sin(theta) * cos(phi);
    float y = sin(theta) * sin(phi);
    float z = cos(theta);

    // Injected WAW data race: non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    sph_coords[idx]     = x;
    sph_coords[3 + idx] = y;
    sph_coords[6 + idx] = z;

    __syncthreads();
}
