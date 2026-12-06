// task: Aggregate number of paths (int) where P&L falls below a threshold using atomic increment.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   count: int - total number of paths
// bounds: count > 0
// launch: grid stride loop, block size must be 1

extern "C" __global__ void kernel_entry(int* d_paths, float* d_pls, int threshold, int* d_result) {
    long long idx = blockIdx.x;
    if (idx >= gridDim.x) return;

    const int count = d_paths[idx];
    const float* pls = &d_pls[idx * count];
    int result = 0;

    for (int i = 0; i < count; ++i) {
        if (pls[i] < threshold) {
            // Injected write-after-write race
            *d_result += 1;
        }
    }
}
