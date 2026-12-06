// task: Generate primary camera rays with double precision (double4 origin, double4 direction).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   origins: pointer to array of double4 origins
// bounds: origins is not null and has enough elements for the grid size
// launch: grid size must match the number of origins

__device__ double4 generate_ray(double4 origin, int index) {
    // Example ray generation logic (could be more complex)
    return make_double4(origin.x + index, origin.y + index * 2.0, origin.z + index * 3.0, 1.0);
}

extern "C" __global__ void kernel_entry(double4* origins, double4* rays, int num_rays) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_rays) {
        double4 ray = generate_ray(origins[idx], idx); // Remove __syncthreads() here
        rays[idx] = ray;                                // Swap order of read and write
    }
}
