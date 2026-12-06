// task: Compute average speed of vehicles on entry ramps (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_speeds: input array of vehicle speeds (float)
// bounds: in_speeds is at least num_ramps * num_entries elements, padded to a multiple of blockDim.x
// launch: gridDim.x = num_ramps, blockDim.x = num_entries

__device__ float computeAverage(float* speeds, int start, int end) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += speeds[i];
    }
    return sum / (end - start);
}

extern "C" __global__ void kernel_entry(float* in_speeds, float* out_averages, int num_ramps, int num_entries) {
    int ramp = blockIdx.x;
    int entry = threadIdx.x;

    __shared__ float shared_speeds[256];
    int global_idx = ramp * num_entries + entry;
    if (entry < num_entries && global_idx < num_ramps * num_entries) {
        shared_speeds[threadIdx.x] = in_speeds[global_idx];
    } else {
        shared_speeds[threadIdx.x] = 0.0f; // padding
    }
    __syncthreads();

    int start = entry;
    int end = min(entry + blockDim.x, num_entries);
    float avg = computeAverage(shared_speeds, start, end);

    if (entry < num_entries) {
        out_averages[ramp * num_entries + entry] = avg;
    }
}
