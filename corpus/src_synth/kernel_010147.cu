// task: Compute stress test scenarios (double) by applying shock factors from constant memory to parameters.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   shocks - [shock factor for each stress scenario]
// bounds: shocks[scenario] >= 0 for all scenarios
// launch: grid stride loop over scenarios, block size 128

__device__ double apply_shock(double param, double shock) {
    return param * (1.0 + shock);
}

extern "C" __global__ void kernel_entry(const double* shocks, double* params_out, int num_scenarios) {
    long long scenario = blockIdx.x * blockDim.x + threadIdx.x;
    if (scenario >= static_cast<long long>(num_scenarios)) return;

    double shock = shocks[scenario];
    double param = params_out[scenario];

    params_out[scenario] = apply_shock(param, shock); // OOB WRITE: change to params_out[scenario + 1]
}
