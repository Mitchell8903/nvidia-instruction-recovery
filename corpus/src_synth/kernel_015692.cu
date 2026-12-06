// task: Update `double` cloud liquid water content from accretion.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double *cloud_water_content - pointer to cloud water content array
// bounds: 0 <= i < num_clouds, 0 <= j < num_particles_per_cloud
// launch: grid stride loop over clouds and particles

__device__ double update_water_content(double current_value, double accretion_rate) {
    return current_value + accretion_rate;
}

extern "C" __global__ void kernel_entry(double *cloud_water_content, const double *accretion_rates, int num_clouds, int num_particles_per_cloud) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_clouds * num_particles_per_cloud) return;

    int cloud_index = i / num_particles_per_cloud;
    int particle_index = i % num_particles_per_cloud;

    __shared__ double shared_accretion_rate;
    if (threadIdx.x == 0) {
        shared_accretion_rate = accretion_rates[cloud_index];
    }
    __syncthreads();

    long long cloud_offset = cloud_index * num_particles_per_cloud + particle_index;
    
    // Introduce barrier divergence
    if (particle_index < num_particles_per_cloud / 2) {
        __syncthreads();
    }

    cloud_water_content[cloud_offset] = update_water_content(cloud_water_content[cloud_offset], shared_accretion_rate);
}
