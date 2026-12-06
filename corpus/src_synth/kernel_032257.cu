// task: Detect delivery fraud patterns (int, anomaly detection features, bitwise flags).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   deliveries: int* - input array of delivery IDs
// bounds: deliveries must not be null and size is at least 1
// launch: grid-stride loop over deliveries, block size can vary

__device__ int extract_feature(int delivery_id) {
    // Example feature extraction: check last two bits for anomaly
    return (delivery_id & 0x3);
}

extern "C" __global__ void kernel_entry(int* deliveries, int* anomalies, int num_deliveries) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_deliveries) return;

    // Move the syncthreads before the write to introduce a race
    __syncthreads();

    int feature = extract_feature(deliveries[idx]);
    if (feature != 0) {
        anomalies[idx] = feature;
    } else {
        anomalies[idx] = 0;
    }
}
