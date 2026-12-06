// task: Generate random 3D float points within a bounding box using `curand`
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   out: pointer to output array of floats, bounds: lower and upper bounds of the bounding box as floats, size: number of points to generate
// bounds: out is not null, bounds are valid floats, size > 0
// launch: grid-stride loop with bounds check

__device__ float random_float(curandState* state) {
    return curand_uniform(state);
}

extern "C" __global__ void kernel_entry(float* out, float* bounds, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        curandState state;
        curand_init(idx, 0, 0, &state);
        // Injected WAW race by removing the atomic write
        out[idx] = random_float(&state) * (bounds[1] - bounds[0]) + bounds[0];
    }
}
