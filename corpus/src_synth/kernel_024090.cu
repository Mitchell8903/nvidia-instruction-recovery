// task: Batched Bisection for N intervals, storing results into an array of structs
// injection_type: safe

#include <cuda_runtime.h>

typedef struct {
    float lower;
    float upper;
} Interval;

__device__ float bisection(float (*f)(float), float a, float b, int max_iter) {
    for (int i = 0; i < max_iter; ++i) {
        float c = (a + b) / 2.0f;
        if (f(c) * f(a) < 0) {
            b = c;
        } else {
            a = c;
        }
    }
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(Interval* intervals, float* results, int num_intervals, float (*f)(float), int max_iter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_intervals) {
        Interval interval = intervals[idx];
        float result = bisection(f, interval.lower, interval.upper, max_iter);
        results[idx] = result;
    }
}
