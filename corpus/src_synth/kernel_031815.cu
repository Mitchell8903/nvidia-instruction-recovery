// task: Apply Nagel-Schreckenberg Rule 4: Vehicle Movement (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vel: speed of the vehicle, int
// bounds: grid size is at least 2x1 with periodic boundary conditions
// launch: block size must be 1x1
extern "C" __global__ void kernel_entry(int* vel) {
    const int idx = blockIdx.x;
    const int prev_idx = (idx - 1 + gridDim.x) % gridDim.x;

    // Nagel-Schreckenberg Rule 4: Vehicle Movement
    if (vel[idx] > 0 && vel[prev_idx] == 0) {
        vel[idx]--;
    }

    __syncthreads();
}
