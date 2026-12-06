// task: Update velocity components using a fractional step method (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: input array of floats representing the velocity components
// bounds: 0 <= idx < num_elements, where num_elements is the number of elements in the array
// launch: grid-stride loop with 1D block and grid

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float* u, float dt, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_elements) {
        return;
    }

    // Example operation: update velocity component using a fractional step method
    float old_u = u[idx];
    float new_u = interpolate(old_u, old_u + dt, 0.5f);

    u[idx] = new_u;  // oob_write vulnerability: should be u[idx + 1]
}
