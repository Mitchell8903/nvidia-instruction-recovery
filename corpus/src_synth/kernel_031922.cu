// task: Calculate average travel time per link using `double` (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* travel_times, // [in]: input array of travel times
    double* avg_travel_times,   // [out]: output array of average travel times per link
    int num_links,              // [in]: number of links
    int num_flows               // [in]: number of flows
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_links) return;

    double sum = 0.0;
    for (int flow = 0; flow < num_flows; ++flow) {
        int travel_time_idx = flow * num_links + idx;
        sum += travel_times[travel_time_idx];
    }
    avg_travel_times[idx] = sum / num_flows; // Removed atomic guard
}
