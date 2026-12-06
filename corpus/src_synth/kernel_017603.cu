// task: Calculate N robot link mass matrix terms from inertia tensors (float, kinematics component)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T* out - output array for mass matrix terms
//         const float* inertiast - input array of inertia tensors
//         int n_links - number of robot links
// bounds: 0 <= i < n_links for all indices
// launch: gridDim.x * blockDim.x >= n_links

__device__ void calculateMassMatrixTerms(float& out, const float* inertiast, int idx) {
    // Assuming a simple diagonal inertia tensor representation
    out = inertiast[idx];
}

extern "C" __global__ void kernel_entry(float* out, const float* inertiast, int n_links) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n_links) {  // Out-of-bounds write vulnerability
        calculateMassMatrixTerms(out[i], inertiast, i);
    }
}
