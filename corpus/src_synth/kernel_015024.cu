// task: Calculate particle azimuthal angle (phi) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: float pointer to X coordinates, y: float pointer to Y coordinates, num_particles: int number of particles
// bounds: num_particles > 0, x and y arrays are at least num_particles in length
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(float* x, float* y, float* phi, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles && threadIdx.x % 2 == 0) {
        phi[idx] = atan2f(y[idx], x[idx]);
        __syncthreads();
    }
}
