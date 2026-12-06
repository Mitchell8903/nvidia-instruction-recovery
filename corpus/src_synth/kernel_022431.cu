// task: Compare two tour lengths and return shorter (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double compare_and_return_shorter(double length1, double length2) {
    return length1 < length2 ? length1 : length2;
}

extern "C" __global__ void kernel_entry(const double* tour_lengths1, const double* tour_lengths2, double* result, int num_tours) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tours) {
        result[tid] = compare_and_return_shorter(tour_lengths1[tid], tour_lengths2[tid]);
    }
}
