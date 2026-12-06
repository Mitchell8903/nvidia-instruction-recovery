// task: Extract day of week from long long timestamp array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int get_day_of_week(long long timestamp) {
    // Example calculation: Assume timestamp is in seconds since Unix epoch
    int days_since_epoch = (int)(timestamp / 86400);
    return (days_since_epoch + 4) % 7; // Monday = 0, Sunday = 6
}

extern "C" __global__ void kernel_entry(long long *timestamps, int *days_of_week, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        days_of_week[idx] = get_day_of_week(timestamps[idx]); // Removed atomic operation
    }
}
