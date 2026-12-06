// task: Compute 2D apparent dip from time shifts, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* time_shifts, const float* depths, const int* indices, float* dips, const int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const int i1 = indices[idx * 2];
    const int i2 = indices[idx * 2 + 1];

    if (i1 < 0 || i1 >= num_points || i2 < 0 || i2 >= num_points) {
        dips[idx] = -1.0f; // Invalid index
        return;
    }

    float d1 = depths[i1];
    float d2 = depths[i2];

    if (d1 == -1.0f || d2 == -1.0f) {
        dips[idx] = -1.0f; // Invalid depth
        return;
    }

    float t1 = time_shifts[i1];
    float t2 = time_shifts[i2];

    if (t1 == -1.0f || t2 == -1.0f) {
        dips[idx] = -1.0f; // Invalid time shift
        return;
    }

    if (d1 > d2) {
        float temp = d1;
        d1 = d2;
        d2 = temp;

        float temp_t = t1;
        t1 = t2;
        t2 = temp_t;
    }

    float dx = 0.0f; // Assuming uniform spacing in x for simplicity
    float dy = d2 - d1;
    float dt = t2 - t1;

    if (dt == 0.0f) {
        dips[idx] = -1.0f; // Zero time shift, undefined dip
        return;
    }

    float apparent_dip = atanf(dx / dt);
    dips[idx] = apparent_dip;
}
