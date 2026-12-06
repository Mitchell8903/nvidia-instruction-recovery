// task: Join int32 table with float table, then filter results by double condition.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* intTable, const float* floatTable, double condition, int* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Out-of-bounds read
    int intValue = intTable[idx + 1];
    float floatValue = floatTable[idx + 1];

    // Perform join and filter
    if ((intValue % 2 == 0 && floatValue > condition)) {
        result[idx] = intValue;
    } else {
        result[idx] = -1; // Indicate no match
    }
}
