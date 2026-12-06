// task: Identify charge states of intact proteins from MS1 data (double, isotopic pattern matching)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ms1_data: double* - pointer to the MS1 data array
// bounds: ms1_data is at least 1 element long
// launch: grid-stride loop with block size of 256

extern "C" __global__ void kernel_entry(double* ms1_data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    double charge_state = 0.0;
    for (int i = 1; i < n; ++i) {
        if (ms1_data[idx] == ms1_data[i]) continue;
        charge_state += ms1_data[i] - ms1_data[idx];
    }
    ms1_data[idx] = charge_state;
}
