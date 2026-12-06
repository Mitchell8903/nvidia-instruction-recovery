// task: Store `double` precision simulation parameters in `constant memory` to be used by all threads for event calculations.
// injection_type: war_data_race

#include <cuda_runtime.h>

__constant__ double sim_params[10];

extern "C" __global__ void kernel_entry() {
    // Access constant memory without synchronization
    double param = sim_params[threadIdx.x];
    // Use param for calculations
}
