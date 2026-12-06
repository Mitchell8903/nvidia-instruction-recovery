// task: Generate random 2D double points within a bounding box using `curand`
// injection_type: war_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   points - output array to store generated points
// bounds: points must have enough space for gridDim.x * blockDim.x elements, 
//         each of which is a double[2] point.
// launch: Grid-stride loop with bounds check on the index.
extern "C" __global__ void kernel_entry(double* points) {
    curandState state;
    curand_init(clock() + threadIdx.x * gridDim.x + blockIdx.x, 
                blockDim.x * blockIdx.y + threadIdx.y, 0, &state);

    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx < blockDim.x * gridDim.x * 2) {
        points[idx + 1] = curand_uniform_double(&state); // Removed __syncthreads()
        points[idx]     = curand_uniform_double(&state);
    }
}
