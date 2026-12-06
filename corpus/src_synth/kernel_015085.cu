// task: Select events with specific trigger bits active (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* triggers, int* results, int numEvents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numEvents)) return;

    if ((triggers[idx] & 0x1F) == 0x15) { // Example trigger bits: 0x15
        results[idx] = triggers[idx];
    } else {
        results[idx] = -1;
    }
}
