// task: Compute relative transformation between two point clouds using features (FPFH, SAC-IA, double precision)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define XYZ 0x1
#define NORM 0x2
#define FPFH 0x4

extern "C" __global__ void kernel_entry(char* features1, char* features2, float* relative_transform, int num_points, int feature_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Calculate pointers to the current point's features
    char* feat1_ptr = &features1[idx * feature_size];
    char* feat2_ptr = &features2[idx * feature_size];

    double fpfh1[30] __attribute__((aligned(16)));
    double fpfh2[30] __attribute__((aligned(16)));

    // Load features into shared memory
    for (int i = 0; i < feature_size / sizeof(double); ++i) {
        fpfh1[i] = ((double*)feat1_ptr)[i];
        fpfh2[i] = ((double*)feat2_ptr)[i];
    }

    // Compute relative transformation
    double transform[4][4] = {0};
    for (int i = 0; i < 30; ++i) {
        for (int j = 0; j < 30; ++j) {
            transform[i / 5][j % 5] += fpfh1[i] * fpfh2[j];
        }
    }

    __syncthreads(); // Removed synchronization barrier

    // Store the result
    ((double*)relative_transform)[idx * 16 + 0] = transform[0][0]; // Relative rotation (3x3)
    ((double*)relative_transform)[idx * 16 + 1] = transform[0][1];
    ((double*)relative_transform)[idx * 16 + 2] = transform[0][2];
    ((double*)relative_transform)[idx * 16 + 4] = transform[1][0]; // Relative rotation (3x3)
    ((double*)relative_transform)[idx * 16 + 5] = transform[1][1];
    ((double*)relative_transform)[idx * 16 + 6] = transform[1][2];
    ((double*)relative_transform)[idx * 16 + 8] = transform[2][0]; // Relative rotation (3x3)
    ((double*)relative_transform)[idx * 16 + 9] = transform[2][1];
    ((double*)relative_transform)[idx * 16 + 10] = transform[2][2];
}
