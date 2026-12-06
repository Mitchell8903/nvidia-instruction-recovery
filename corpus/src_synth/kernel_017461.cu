// task: Update robot configuration based on joint velocity commands (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos [robot configuration], vel [joint velocity commands]
// bounds: pos is a pointer to a float array of size n, where n is the number of joints.
//         vel is a pointer to a float array of size n.
// launch: grid size (1), block size (n)
extern "C" __global__ void kernel_entry(float* pos, float* vel, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= n) {  // Vulnerable line
        // Update position based on velocity
        pos[idx] += vel[idx];
    }
}
