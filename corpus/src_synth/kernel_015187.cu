// task: Identify `int` cell-centered flags for adaptive mesh refinement (AMR) based on gradients.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *in: input data grid, int w: width, int h: height, int d: depth, char *out: output flags grid
// bounds: 0 <= i < w, 0 <= j < h, 0 <= k < d
// launch: (w + 1) / blockDim.x, (h + 1) / blockDim.y, (d + 1) / blockDim.z

__device__ char cell_flag(float grad_x, float grad_y, float grad_z) {
    if (fabs(grad_x) > 0.1 || fabs(grad_y) > 0.1 || fabs(grad_z) > 0.1) return 1;
    else return 0;
}

extern "C" __global__ void kernel_entry(float *in, int w, int h, int d, char *out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w) return;

    for (int k = 0; k < d; ++k) {
        for (int j = 0; j < h; ++j) {
            int i = static_cast<int>(idx);

            char flag = 0;
            if (i > 0 && i < w - 1) {
                float grad_x = in[(i + 1) * d * h + j * d + k] - in[(i - 1) * d * h + j * d + k];
                flag |= cell_flag(grad_x, 0.0f, 0.0f);
            }
            if (j > 0 && j < h - 1) {
                float grad_y = in[i * d * h + (j + 1) * d + k] - in[i * d * h + (j - 1) * d + k];
                flag |= cell_flag(0.0f, grad_y, 0.0f);
            }
            if (k > 0 && k < d - 1) {
                float grad_z = in[i * d * h + j * d + (k + 1)] - in[i * d * h + j * d + (k - 1)];
                flag |= cell_flag(0.0f, 0.0f, grad_z);
            }

            out[i * d * h + j * d + k] = flag;
        }
    }
}
