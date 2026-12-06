// task: Batched Midpoint Rule for double natural logarithm (log(x)) for batched intervals, storing results in global memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double midpoint_rule_log(double start, double end, int num_points) {
    double sum = 0.0;
    double step = (end - start) / num_points;
    for (int i = 1; i <= num_points; ++i) {
        double x = start + (i - 0.5) * step;
        sum += x > 0 ? log(x) : 0.0; // Bounds check
    }
    return sum * step / num_points;
}

extern "C" __global__ void kernel_entry(double* input_start, double* input_end, int* input_num_points, double* output, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        // Remove the atomicAdd to introduce a WAW race
        output[idx] += midpoint_rule_log(input_start[idx], input_end[idx], input_num_points[idx]);
    }
}
