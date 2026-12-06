// task: Project solution onto physical bounds (double, clamping of pressure/saturation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sol: pointer to solution array [input/output]
//         phys_bounds: array of physical bounds for each component [input]
//         n_components: number of components in the solution and bounds arrays [input]
// bounds: sol[i] is a double, phys_bounds[i] is a double
// launch: grid stride loop over sol elements

extern "C" __global__ void kernel_entry(double* sol, const double* phys_bounds, int n_components) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_components) return;

    // Clamp solution values to physical bounds
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    sol[idx] = fmax(phys_bounds[idx], fmin(sol[idx], phys_bounds[n_components + idx]));
}
