// task: Evaluate a linear interpolation of boundary values onto ghost cells (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f_in[0]: input data, f_out[1]: output data, nx[2]: grid size, dx[3]: cell size, idx[4]: ghost cell index
// bounds: 0 <= idx < nx
// launch: at least one block with a single thread

extern "C" __global__ void kernel_entry(float* f_in, float* f_out, int* nx, float* dx, int* idx) {
    const int i = *idx;
    if (i >= 0 && i < *nx) return;

    int j = i < 0 ? -i - 1 : i;
    float f_j = f_in[j];
    float f_next = f_in[(j + 1) % *nx];

    float x = static_cast<float>(abs(i)) / *dx;
    float interpolated_value = (1.0f - x) * f_j + x * f_next;

    if (threadIdx.x == 0 && i < 0) {
        f_out[-i] = interpolated_value;
    } else {
        f_out[i] = interpolated_value;
    }

    __syncthreads(); // divergent barrier
}
