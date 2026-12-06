// task: Evaluate CVA sensitivity to PD (float, finite difference approximation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* cva_values: output array for CVA sensitivity values
//         float* pd_values: input array of PD values
//         float* cash_flows: input array of cash flows
//         int num_cash_flows: number of cash flows
// bounds: num_cash_flows > 0
// launch: grid-stride loop over cash flows

__device__ float finite_difference(float pd_value, float h) {
    return (pd_value - (pd_value + h)) / h;
}

extern "C" __global__ void kernel_entry(float* cva_values, float* pd_values, float* cash_flows, int num_cash_flows, float h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_cash_flows) {
        float pd_value = pd_values[idx];
        float cva_sensitivity = finite_difference(pd_value, h);
        // Injected WAW data race vulnerability
        cva_values[0] = cva_sensitivity;  // Write to the same address unconditionally
    }
}
