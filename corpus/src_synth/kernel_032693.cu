// task: Biochemical reaction rate calculation (float, mass action kinetics)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   conc1: float - concentration of reactant 1
//         conc2: float - concentration of reactant 2
//         kcat:  float - catalytic constant
// bounds: conc1, conc2 >= 0
// launch: block size (1, 1, 1)
extern "C" __global__ void kernel_entry(float *out_rate) {
    const int idx = threadIdx.x;

    // Access global memory with bounds check
    float rate = 0.0f;
    if (idx == 0) {
        float conc1 = __ldg(&conc1);
        float conc2 = __ldg(&conc2);
        float kcat = __ldg(&kcat);

        // Calculate reaction rate using mass action kinetics
        rate = kcat * conc1 * conc2;
    }

    // Store the result in global memory
    out_rate[idx] = rate;

    // Remove the syncthreads to introduce a RAW race
}
