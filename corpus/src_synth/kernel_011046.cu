// task: Filter char[16] (UUID) column by equality using string compare.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* __restrict__ uuids, const char* target_uuid, int* __restrict__ output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    const char* uuid = &uuids[idx * 16];
    bool match = true;
    for (int i = 0; i < 16 && match; ++i) {
        match = uuid[i] == target_uuid[i];
    }

    output[idx] = match ? 1 : 0;
}
