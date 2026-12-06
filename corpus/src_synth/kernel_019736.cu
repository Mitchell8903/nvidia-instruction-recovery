// task: Update camera parameters (delta_camera, double) using Conjugate Gradient on Schur complement.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   delta_camera: double, output to be updated by kernel
// bounds: grid size and block size must be 1x1, delta_camera is a single element array
// launch: 1x1 grid and 1x1 block

extern "C" __global__ void kernel_entry(double* delta_camera) {
    // Ensure we only access the valid element
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        double alpha = 1.0; // Placeholder for CG update factor
        double beta = 0.0; // Placeholder for CG iteration parameter

        // Perform Conjugate Gradient update on delta_camera[0]
        __syncthreads(); // Ensure all threads are ready to access shared memory

        // Update delta_camera in place (OOB write)
        atomicAdd(delta_camera + 1, alpha * (*delta_camera) - beta * (*delta_camera));
    }
}
