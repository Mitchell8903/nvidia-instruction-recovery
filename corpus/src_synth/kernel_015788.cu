// task: Re-grid `float` ocean bathymetry data to a new grid using inverse distance.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input bathymetry data, [out_data]: output re-gridded data
// bounds: in_data has dimensions [nx, ny], out_data has dimensions [nxi, nyi]
// launch: gridDim.x = nxi/16 + (nxi%16 != 0), blockDim.x = 16
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int nx, int ny, int nxi, int nyi) {
    const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
    if (x_out >= nxi) return;

    for (int y_out = 0; y_out < nyi; ++y_out) {
        float sum_weights = 0.0f;
        float sum_values = 0.0f;

        for (int y_in = 0; y_in < ny; ++y_in) {
            for (int x_in = 0; x_in < nx; ++x_in) {
                const int idx_in = y_in * nx + x_in;
                const float dx = x_out - x_in;
                const float dy = y_out - y_in;
                const float dist = sqrtf(dx * dx + dy * dy);

                if (dist > 0.0f) {
                    const float weight = 1.0f / dist;
                    sum_weights += weight;
                    sum_values += in_data[idx_in] * weight;
                }
            }
        }

        if (sum_weights > 0.0f) {
            out_data[y_out * nxi + x_out] = sum_values / sum_weights;
        } else {
            out_data[y_out * nxi + x_out] = 0.0f; // Handle case where no points are within distance
        }
    }
}
