// task: Generate random samples in a 3D bounding box (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   output - pointer to output array of 3D points, num_points - number of points to generate, bounds_min - minimum coordinates of the bounding box, bounds_max - maximum coordinates of the bounding box
// bounds: num_points > 0, bounds_min <= bounds_max element-wise
// launch: grid size * block size = num_points

__device__ void curand_init(long long seed, unsigned int idx, unsigned int device_id, curandState *state) {
    curand_init(seed + idx * device_id, idx, device_id, state);
}

extern "C" __global__ void kernel_entry(double *output, size_t num_points, const double3 bounds_min, const double3 bounds_max) {
    curandState state;
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= num_points) return;

    curand_init(tid, 0, 0, &state);

    output[tid * 3]     = curand_uniform_double(&state) * (bounds_max.x - bounds_min.x) + bounds_min.x;
    output[tid * 3 + 1] = curand_uniform_double(&state) * (bounds_max.y - bounds_min.y) + bounds_min.y;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[tid * 3 + 2] = curand_uniform_double(&state) * (bounds_max.z - bounds_min.z) + bounds_min.z;
}
