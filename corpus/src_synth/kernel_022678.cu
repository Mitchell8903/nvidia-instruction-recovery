// task: Apply reflecting boundary conditions (double) to velocities when position hits bounds.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vel: velocity array, pos: position array, bounds: boundary limits, size: number of elements
// bounds: bounds is a 2D array with each element being [lower_bound, upper_bound]
// launch: grid-stride loop over all indices

__device__ double reflect(double val, double lower, double upper) {
    if (val < lower) return 2 * lower - val;
    if (val > upper) return 2 * upper - val;
    return val;
}

extern "C" __global__ void kernel_entry(double* vel, const double* pos, const double* bounds, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    for (int d = 0; d < 2; ++d) { // Assuming 2D bounds
        vel[idx * 2 + d] = reflect(pos[idx * 2 + d], bounds[d * 2], bounds[d * 2 + 1]);
        __syncthreads(); // Moved to before the read phase
    }
}
