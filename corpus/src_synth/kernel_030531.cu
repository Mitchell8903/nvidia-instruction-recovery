// task: CEM compute electromagnetic torque on a dipole (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* dipole_moment - input dipole moment vector (3 elements)
// bounds: -100 <= dipole_moment[i] <= 100 for i = 0, 1, 2
// launch: 1 block with 1 thread

extern "C" __global__ void kernel_entry(float* dipole_moment) {
    const int idx = threadIdx.x;
    if (idx < 3) {
        // Example operation: simply multiply each element by 2
        dipole_moment[idx] *= 2.0f;
    }
}
