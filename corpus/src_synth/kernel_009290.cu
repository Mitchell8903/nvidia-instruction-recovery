// task: Calculate base coverage and quality sum for genomic intervals, `float` sum, `int` count.
// injection_type: safe

#include <cuda_runtime.h>

// args:   intervals - input genomic intervals [start, end), counts - count of bases in each interval, qualities - base qualities for each base, coverage - output coverage array, quality_sum - output quality sum array
// bounds: intervals length is n, counts and qualities are valid for each index, coverage and quality_sum are large enough to hold n elements
// launch: block size of at least 32, grid size such that total threads cover all intervals

extern "C" __global__ void kernel_entry(const int* intervals, const int* counts, const float* qualities, float* coverage, float* quality_sum) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < intervals[1] - intervals[0]) {
        const int start = intervals[idx];
        const int end = intervals[idx + 1];
        const int count = counts[idx];
        const float* quality_ptr = qualities + start;

        __shared__ int shared_count;
        __shared__ float shared_quality_sum;
        if (threadIdx.x == 0) {
            shared_count = 0;
            shared_quality_sum = 0.0f;
        }
        __syncthreads();

        atomicAdd(&coverage[start], count);
        atomicAdd(&coverage[end - 1], count);

        for (int i = start; i < end; ++i) {
            atomicAdd(&shared_count, 1);
            atomicAdd(&shared_quality_sum, quality_ptr[i]);
        }

        __syncthreads();

        if (threadIdx.x == 0) {
            coverage[start] -= shared_count - count;
            coverage[end - 1] -= shared_count - count;
            atomicAdd(quality_sum + start, shared_quality_sum);
        }
    }
}
