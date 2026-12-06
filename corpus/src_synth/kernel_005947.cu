// task: Batched point validation on Edwards curve.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define POINTS_PER_THREAD 4

__device__ bool edwards_validate(char2 point) {
    char x = point.x;
    char y = point.y;
    long long xx = (long long)x * x;
    long long yy = (long long)y * y;
    long long sum = (xx + yy + 3) % 17;
    return sum == 0;
}

extern "C" __global__ void kernel_entry(char2* points, char valid[]) {
    int point_index = blockIdx.x * blockDim.x + threadIdx.x * POINTS_PER_THREAD;

    for (int i = 0; i < POINTS_PER_THREAD && point_index + i < gridDim.x * blockDim.x / POINTS_PER_THREAD; ++i) {
        char2 point = points[point_index + i];
        valid[point_index + i] = edwards_validate(point);
    }
}
